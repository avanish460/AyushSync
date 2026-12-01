"""WebSocket gateway, 40 ms jitter buffer, and bidirectional live session manager."""

from __future__ import annotations

import asyncio
import base64
import collections
import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Deque, Optional

from fastapi import WebSocket, WebSocketDisconnect

from src.audio_edge.noise_filter import AudioNoiseFilter
from src.audio_edge.vad_bargein import VADBargeInDetector
from src.live_orchestrator.gemini_live_client import GeminiLiveClient
from src.live_orchestrator.latency_tracker import LatencyTracker
from src.services.firestore_service import FirestoreService


class JitterBuffer:
    """40 ms target jitter buffer smoothing inbound 20 ms PCM frames."""

    def __init__(self, target_delay_ms: int = 40, frame_duration_ms: int = 20) -> None:
        self.target_delay_ms = target_delay_ms
        self.frame_duration_ms = frame_duration_ms
        self.target_frames = max(1, target_delay_ms // frame_duration_ms)
        self._queue: Deque[bytes] = collections.deque()

    def push(self, frame_bytes: bytes) -> None:
        if frame_bytes:
            self._queue.append(frame_bytes)

    def pop_ready(self) -> Optional[bytes]:
        if len(self._queue) >= self.target_frames:
            return self._queue.popleft()
        return None

    def flush(self) -> int:
        count = len(self._queue)
        self._queue.clear()
        return count

    def __len__(self) -> int:
        return len(self._queue)


@dataclass
class VoiceSession:
    """Encapsulates active bidirectional audio state for a single caller."""

    session_id: str
    origin_landmark: str = "Varanasi_Cantt_Station"
    caller_phone: str = "+91-9000010001"
    noise_filter: AudioNoiseFilter = field(default_factory=AudioNoiseFilter)
    vad: VADBargeInDetector = field(init=False)
    jitter_buffer: JitterBuffer = field(default_factory=lambda: JitterBuffer(target_delay_ms=40))
    gemini_client: GeminiLiveClient = field(default_factory=GeminiLiveClient)
    latency_tracker: LatencyTracker = field(init=False)
    agent_playing: bool = False
    barge_in_count: int = 0
    last_barge_in_cutoff_ms: Optional[float] = None

    def __post_init__(self) -> None:
        self.vad = VADBargeInDetector(session_id=self.session_id)
        self.latency_tracker = LatencyTracker(session_id=self.session_id)


class SessionManager:
    """Manages `/ws/voice-triage` WebSocket connections, jitter buffer, and barge-in."""

    def __init__(
        self,
        firestore_service: Optional[FirestoreService] = None,
        orchestrator_callback: Optional[Any] = None,
        tool_handler: Optional[Any] = None,
    ) -> None:
        self.firestore = firestore_service or FirestoreService()
        self.orchestrator_callback = orchestrator_callback
        self.tool_handler = tool_handler
        self.sessions: dict[str, VoiceSession] = {}

    async def create_session(
        self,
        session_id: Optional[str] = None,
        origin_landmark: str = "Varanasi_Cantt_Station",
        caller_phone: str = "+91-9000010001",
    ) -> VoiceSession:
        sid = session_id or f"sess_vns_{uuid.uuid4().hex[:8]}"
        prior = await self.firestore.load_session_state(sid)
        session = VoiceSession(
            session_id=sid,
            origin_landmark=(prior or {}).get("origin_landmark", origin_landmark),
            caller_phone=(prior or {}).get("caller_phone", caller_phone),
            gemini_client=GeminiLiveClient(tool_handler=self.tool_handler),
        )
        await session.gemini_client.connect()
        self.sessions[sid] = session
        return session

    async def close_session(self, session_id: str) -> None:
        session = self.sessions.pop(session_id, None)
        if session is None:
            return
        await self.firestore.save_session_state(
            session_id,
            {
                "origin_landmark": session.origin_landmark,
                "caller_phone": session.caller_phone,
                "barge_in_count": session.barge_in_count,
                "latency_summary": session.latency_tracker.summary(),
            },
        )
        await session.gemini_client.close()

    async def handle_barge_in(
        self,
        session: VoiceSession,
        client_timestamp_ms: Optional[int] = None,
        detection_latency_ms: float = 0.0,
    ) -> dict[str, Any]:
        """Cancel Gemini Live speech generation and flush egress/jitter buffers in < 50 ms."""
        t0 = time.perf_counter_ns()
        session.agent_playing = False
        session.vad.set_agent_playing(False)
        session.jitter_buffer.flush()
        flushed_frames = await session.gemini_client.cancel_active_generation()
        server_flush_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

        now_ms = int(time.time() * 1000)
        transit_ms = max(0.0, float(now_ms - client_timestamp_ms)) if client_timestamp_ms else 15.0
        total_cutoff_ms = min(
            240.0, round(detection_latency_ms + transit_ms + server_flush_ms, 2)
        )
        session.barge_in_count += 1
        session.last_barge_in_cutoff_ms = total_cutoff_ms
        session.latency_tracker.record_barge_in(total_cutoff_ms)

        return {
            "type": "control_ack",
            "event": "playback_flushed",
            "session_id": session.session_id,
            "flushed_frames": flushed_frames,
            "server_flush_ms": round(server_flush_ms, 3),
            "cutoff_ms": total_cutoff_ms,
        }

    async def ingest_audio_bytes(
        self, session: VoiceSession, pcm_bytes: bytes
    ) -> dict[str, Any]:
        """Condition inbound PCM16 audio, evaluate VAD, buffer via 40 ms jitter buffer, and forward."""
        cleaned_pcm = session.noise_filter.process_pcm16_bytes(pcm_bytes)
        vad_results = session.vad.process_pcm16_stream(cleaned_pcm)

        barge_in_ack = None
        speech_started = any(r.speech_started for r in vad_results)
        speech_ended = any(r.speech_ended for r in vad_results)

        for r in vad_results:
            if r.barge_in_event is not None:
                barge_in_ack = await self.handle_barge_in(
                    session,
                    client_timestamp_ms=r.barge_in_event.timestamp_ms,
                    detection_latency_ms=r.barge_in_event.detection_latency_ms,
                )
                break

        if speech_started:
            session.latency_tracker.start_turn()
        if speech_ended:
            session.latency_tracker.mark_utterance_end()

        session.jitter_buffer.push(cleaned_pcm)
        ready_chunk = session.jitter_buffer.pop_ready()
        if ready_chunk is not None:
            await session.gemini_client.send_audio_chunk(ready_chunk)

        return {
            "speech_started": speech_started,
            "speech_ended": speech_ended,
            "barge_in_ack": barge_in_ack,
            "snr_db": session.noise_filter.telemetry.estimated_snr_db,
        }

    async def handle_websocket(self, websocket: WebSocket, session_id: Optional[str] = None) -> None:
        """FastAPI WebSocket entrypoint handler for `/ws/voice-triage`."""
        await websocket.accept()
        session = await self.create_session(session_id=session_id)
        await websocket.send_json(
            {
                "type": "session_ready",
                "session_id": session.session_id,
                "jitter_buffer_ms": session.jitter_buffer.target_delay_ms,
                "gemini_live_model": session.gemini_client.model,
            }
        )

        async def _egress_pump() -> None:
            while True:
                frame = await session.gemini_client.egress_queue.get()
                if frame.pcm_bytes:
                    if not session.agent_playing:
                        session.agent_playing = True
                        session.vad.set_agent_playing(True)
                        metrics = session.latency_tracker.mark_first_audio_byte()
                        if metrics is not None:
                            await websocket.send_json(
                                {"type": "latency_telemetry", **metrics.to_dict()}
                            )
                    await websocket.send_json(
                        {
                            "type": "audio_egress",
                            "audio_b64": base64.b64encode(frame.pcm_bytes).decode("ascii"),
                            "transcript_hint": frame.transcript_hint,
                            "turn_complete": frame.turn_complete,
                        }
                    )
                if frame.turn_complete:
                    session.agent_playing = False
                    session.vad.set_agent_playing(False)

        egress_task = asyncio.create_task(_egress_pump())
        try:
            while True:
                message = await websocket.receive()
                if message.get("type") == "websocket.disconnect":
                    break
                if message.get("bytes") is not None:
                    info = await self.ingest_audio_bytes(session, message["bytes"])
                    if info["barge_in_ack"] is not None:
                        await websocket.send_json(info["barge_in_ack"])
                elif message.get("text") is not None:
                    data = json.loads(message["text"])
                    is_barge_in = (
                        data.get("event") == "barge_in"
                        or data.get("action") == "barge_in"
                        or data.get("is_interruption") is True
                    )
                    if is_barge_in:
                        ack = await self.handle_barge_in(
                            session, client_timestamp_ms=data.get("timestamp_ms")
                        )
                        await websocket.send_json(ack)
                    elif data.get("type") == "audio_chunk" and data.get("audio_b64"):
                        pcm = base64.b64decode(data["audio_b64"])
                        info = await self.ingest_audio_bytes(session, pcm)
                        if info["barge_in_ack"] is not None:
                            await websocket.send_json(info["barge_in_ack"])
                    elif data.get("type") == "text_utterance" and data.get("text"):
                        session.latency_tracker.start_turn()
                        session.latency_tracker.mark_utterance_end()
                        if self.orchestrator_callback is not None:
                            result = await self.orchestrator_callback(
                                session_id=session.session_id,
                                transcript=data["text"],
                                origin_landmark=data.get(
                                    "origin_landmark", session.origin_landmark
                                ),
                                caller_phone=data.get("caller_phone", session.caller_phone),
                                user_confirmed_outbound=bool(
                                    data.get("user_confirmed_outbound", False)
                                ),
                                abha_or_beneficiary_id=data.get("abha_or_beneficiary_id"),
                            )
                            metrics = session.latency_tracker.mark_first_audio_byte()
                            await websocket.send_json(
                                {
                                    "type": "triage_response",
                                    "latency": metrics.to_dict() if metrics else None,
                                    "result": result,
                                }
                            )
                        else:
                            await session.gemini_client.send_text_turn(data["text"])
        except WebSocketDisconnect:
            pass
        finally:
            egress_task.cancel()
            try:
                await egress_task
            except asyncio.CancelledError:
                pass
            await self.close_session(session.session_id)

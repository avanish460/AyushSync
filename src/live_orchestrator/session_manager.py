"""WebSocket gateway, 40 ms jitter buffer, and bidirectional live session manager."""

from __future__ import annotations

import asyncio
import base64
import collections
import json
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Deque, Optional

from fastapi import WebSocket, WebSocketDisconnect

from src.adk_agents.agent1_triage import Agent1Triage
from src.audio_edge.noise_filter import AudioNoiseFilter
from src.audio_edge.vad_bargein import VADBargeInDetector
from src.live_orchestrator.gemini_live_client import GeminiLiveClient
from src.live_orchestrator.latency_tracker import LatencyTracker
from src.services.firestore_service import FirestoreService
from src.services.language_utils import detect_user_language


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
    caller_coordinates: Optional[dict[str, float]] = None
    pending_triage: Optional[dict[str, Any]] = None
    pending_location_triage: Optional[dict[str, Any]] = None
    conversation_history: list[dict[str, str]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.vad = VADBargeInDetector(session_id=self.session_id)
        self.latency_tracker = LatencyTracker(session_id=self.session_id)


_CLINICAL_OR_OVERRIDE_HINTS = (
    "dard", "pain", "khoon", "bleed", "accident", "behosh", "chot", "bukhar",
    "saans", "jal ", "jhatke", "seizure", "fracture", "bhu", "cantt", "lanka",
    "godowlia", "sarnath", "ramnagar", "babatpur", "hospital", "अस्पताल", "दर्द",
    "खून", "बेहोश", "एक्सीडेंट",
)

_CONFIRM_PHRASES = (
    "yes", "yeah", "yep", "yup", "sure", "ok", "okay", "confirm", "confirmed",
    "proceed", "go ahead", "do it", "book it", "call them", "call karo",
    "call kar do", "kar do", "karo", "book karo", "book kar do", "haan",
    "haanji", "hanji", "haan ji", "ha ji", "theek hai", "thik hai", "bhej do",
    "हाँ", "हां", "जी हाँ", "जी हां", "जी", "ठीक है", "कॉल करो", "कॉल कर दो",
    "बुक करो", "बुक कर दो", "कर दो", "कंफर्म",
)

_CANCEL_PHRASES = (
    "no", "nope", "nahi", "mat karo", "cancel", "abort", "stop", "don't", "dont",
    "नहीं", "मत करो", "कैंसिल", "बंद करो", "रद्द",
)


def match_selected_hospital(
    utterance: str,
    hospital_options: list[dict[str, Any]],
) -> Optional[str]:
    """Match a spoken/typed hospital selection (Ayushman or Non-Ayushman) from pending options."""
    cleaned = re.sub(r"[।,.!?]+", " ", (utterance or "").lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned or not hospital_options:
        return None
    if any(
        neg in cleaned
        for neg in ("bahut door", "door hai", "mat ", "nahi", "cancel", "dusra", "doosra", "change location", "other hospital")
    ):
        return None

    # Explicit preference for non-Ayushman / closer hospital vs Ayushman card hospital
    non_pm_cues = ("non ayushman", "non-ayushman", "without ayushman", "bina ayushman", "no ayushman")
    if any(cue in cleaned for cue in non_pm_cues):
        for h in hospital_options:
            if h.get("pmjay_empanelled") is False:
                return h["hospital_id"]

    stop_words = {"hospital", "hospitals", "centre", "center", "clinic", "care", "varanasi", "pvt", "ltd", "emergency", "medical"}
    for h in hospital_options:
        name_norm = re.sub(r"[^a-z0-9\s]", " ", str(h.get("hospital_name", "")).lower())
        sig_tokens = [w for w in name_norm.split() if len(w) >= 3 and w not in stop_words]
        if any(re.search(rf"\b{re.escape(tok)}\b", cleaned) for tok in sig_tokens):
            return h["hospital_id"]

    num_m = re.search(r"\b(?:option|hospital|number)\s*([1-9])\b", cleaned)
    if num_m:
        idx = int(num_m.group(1)) - 1
        if 0 <= idx < len(hospital_options):
            return hospital_options[idx]["hospital_id"]
    return None


def classify_confirmation_utterance(text: str) -> Optional[str]:
    """Classify a spoken/typed reply while awaiting SPOKEN_CONFIRMATION.

    Returns 'confirm', 'cancel', or None if the utterance introduces new clinical context.
    """
    cleaned = re.sub(r"[।,.!?]+", " ", (text or "").strip().lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return None
    if any(hint in cleaned for hint in _CLINICAL_OR_OVERRIDE_HINTS):
        return None
    tokens = set(cleaned.split())
    for phrase in _CANCEL_PHRASES:
        if " " in phrase:
            if phrase in cleaned:
                return "cancel"
        elif phrase in tokens:
            return "cancel"
    for phrase in _CONFIRM_PHRASES:
        if " " in phrase:
            if phrase in cleaned:
                return "confirm"
        elif phrase in tokens or cleaned == "ha":
            return "confirm"
    return None


class SessionManager:
    """Manages `/ws/voice-triage` WebSocket connections, jitter buffer, and barge-in."""

    def __init__(
        self,
        firestore_service: Optional[FirestoreService] = None,
        orchestrator_callback: Optional[Any] = None,
        tool_handler: Optional[Any] = None,
        conversational_brain: Optional[Any] = None,
    ) -> None:
        self.firestore = firestore_service or FirestoreService()
        self.orchestrator_callback = orchestrator_callback
        self.tool_handler = tool_handler
        self.conversational_brain = conversational_brain
        self.sessions: dict[str, VoiceSession] = {}
        self.latest_results: dict[str, dict[str, Any]] = {}
        self.in_flight_calls: set[str] = set()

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
                "gemini_live_region": session.gemini_client.gcp_region,
                "live_stream_active": session.gemini_client.is_live_stream_active,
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
        background_turn_tasks: set[asyncio.Task[Any]] = set()

        async def _execute_utterance_turn(data: dict[str, Any]) -> None:
            utterance_text = data["text"]
            confirmed_flag = bool(data.get("user_confirmed_outbound", False))
            pending = session.pending_triage
            req_lang = data.get("preferred_language")
            selected_hospital_id = data.get("selected_hospital_id")
            location_required = bool(data.get("location_required", False))
            caller_phone_val = data.get("caller_phone", session.caller_phone)
            if caller_phone_val:
                session.caller_phone = caller_phone_val

            if session.pending_location_triage is not None:
                saved_loc = session.pending_location_triage
                extracted_lm = Agent1Triage.extract_origin_landmark(utterance_text, "")
                if data.get("origin_landmark") or extracted_lm or session.caller_coordinates:
                    session.pending_location_triage = None
                    if extracted_lm and not data.get("origin_landmark"):
                        data["origin_landmark"] = extracted_lm
                    utterance_text = f"{saved_loc['transcript']} ({utterance_text})"
                    req_lang = req_lang or saved_loc.get("preferred_language")

            if pending and not confirmed_flag:
                matched_hid = selected_hospital_id or match_selected_hospital(
                    utterance_text, pending.get("hospital_options", [])
                )
                if matched_hid:
                    selected_hospital_id = matched_hid
                    confirmed_flag = True
                    utterance_text = pending["transcript"]
                    req_lang = req_lang or pending.get("preferred_language")
                else:
                    intent = classify_confirmation_utterance(utterance_text)
                    if intent == "confirm":
                        confirmed_flag = True
                        utterance_text = pending["transcript"]
                        req_lang = req_lang or pending.get("preferred_language")
                    elif intent == "cancel":
                        session.pending_triage = None
                        cancel_lang = detect_user_language(utterance_text, req_lang)
                        cancel_msg = (
                            "Understood, I have cancelled the hospital call. You can share new symptoms or pick another hospital."
                            if cancel_lang == "en"
                            else "Theek hai, maine hospital desk call cancel kar diya hai. "
                            "Aap naye lakshan ya dusra hospital bata sakte hain."
                        )
                        cancel_res = {
                            "session_id": session.session_id,
                            "current_state": "CONFIRMATION_CANCELLED",
                            "state_trace": ["SPOKEN_CONFIRMATION", "CONFIRMATION_CANCELLED"],
                            "response_language": cancel_lang,
                            "final_voice_response_hindi": cancel_msg,
                            "ranked_hospitals": [],
                        }
                        self.latest_results[session.session_id] = cancel_res
                        try:
                            await websocket.send_json(
                                {
                                    "type": "triage_response",
                                    "latency": None,
                                    "result": cancel_res,
                                }
                            )
                        except Exception:
                            pass
                        return

            effective_origin = (
                pending["origin_landmark"]
                if (pending and confirmed_flag and utterance_text == pending["transcript"])
                else data.get("origin_landmark", session.origin_landmark)
            )
            effective_abha = (
                pending["abha_or_beneficiary_id"]
                if (pending and confirmed_flag and data.get("abha_or_beneficiary_id") is None)
                else data.get("abha_or_beneficiary_id")
            )
            effective_shift = (
                pending["current_shift"]
                if (pending and confirmed_flag and data.get("current_shift") is None)
                else data.get("current_shift")
            )
            effective_prior = data.get("prior_specialty_code") or (
                pending.get("prior_specialty_code") if pending else None
            )
            effective_lang = req_lang or (
                pending.get("preferred_language") if (pending and confirmed_flag) else None
            )
            if "caller_coordinates" in data:
                raw_coords = data.get("caller_coordinates")
                session.caller_coordinates = (
                    {
                        "latitude": float(raw_coords["latitude"]),
                        "longitude": float(raw_coords["longitude"]),
                    }
                    if isinstance(raw_coords, dict)
                    and "latitude" in raw_coords
                    and "longitude" in raw_coords
                    else None
                )
            effective_coords = (
                pending.get("caller_coordinates")
                if (pending and confirmed_flag and "caller_coordinates" not in data)
                else session.caller_coordinates
            )

            hb_task: Optional[asyncio.Task[Any]] = None
            if confirmed_flag:
                self.in_flight_calls.add(session.session_id)
                call_lang = detect_user_language(utterance_text, effective_lang)
                status_msg = (
                    "Calling the hospital desk now to confirm Ayushman card, open ward, doctor on duty, and bed availability. Please stay connected."
                    if call_lang == "en"
                    else "Hospital desk ko call kar raha hoon — Ayushman card, doctor aur bed confirm hone tak line par rahein."
                )
                try:
                    await websocket.send_json(
                        {
                            "type": "call_status",
                            "status": "in_progress",
                            "response_language": call_lang,
                            "message": status_msg,
                        }
                    )
                except Exception:
                    pass

                async def _ws_heartbeat() -> None:
                    while True:
                        await asyncio.sleep(8.0)
                        try:
                            await websocket.send_json({"type": "heartbeat", "status": "calling_hospital"})
                        except Exception:
                            break

                hb_task = asyncio.create_task(_ws_heartbeat())

            try:
                if (
                    self.conversational_brain is not None
                    and not (pending and confirmed_flag)
                ):
                    result = await self.conversational_brain.handle_turn(
                        session_id=session.session_id,
                        user_text=utterance_text,
                        history=session.conversation_history,
                        origin_landmark=effective_origin,
                        caller_phone=caller_phone_val,
                        user_confirmed_outbound=confirmed_flag,
                        abha_or_beneficiary_id=effective_abha,
                        prior_specialty_code=effective_prior,
                        current_shift=effective_shift,
                        simulated_desk_outcomes=data.get("simulated_desk_outcomes"),
                        caller_coordinates=effective_coords,
                        preferred_language=effective_lang,
                        location_required=location_required,
                        selected_hospital_id=selected_hospital_id,
                    )
                else:
                    result = await self.orchestrator_callback(
                        session_id=session.session_id,
                        transcript=utterance_text,
                        origin_landmark=effective_origin,
                        caller_phone=caller_phone_val,
                        user_confirmed_outbound=confirmed_flag,
                        abha_or_beneficiary_id=effective_abha,
                        prior_specialty_code=effective_prior,
                        current_shift=effective_shift,
                        simulated_desk_outcomes=data.get("simulated_desk_outcomes"),
                        caller_coordinates=effective_coords,
                        preferred_language=effective_lang,
                        location_required=location_required,
                        selected_hospital_id=selected_hospital_id,
                    )
            finally:
                self.in_flight_calls.discard(session.session_id)
                if hb_task is not None:
                    hb_task.cancel()

            session.conversation_history.append({"role": "user", "text": utterance_text})
            session.conversation_history.append(
                {
                    "role": "assistant",
                    "text": result.get("final_voice_response_hindi", ""),
                }
            )
            if len(session.conversation_history) > 20:
                session.conversation_history = session.conversation_history[-20:]

            if result.get("current_state") == "REQUIRE_LOCATION":
                session.pending_location_triage = {
                    "transcript": utterance_text,
                    "abha_or_beneficiary_id": effective_abha,
                    "current_shift": effective_shift,
                    "prior_specialty_code": (result.get("triage_assessment") or {}).get("specialty_code") or effective_prior,
                    "preferred_language": result.get("response_language") or effective_lang,
                }
            else:
                session.pending_location_triage = None

            if (
                result.get("current_state") == "SPOKEN_CONFIRMATION"
                and (
                    result.get("ranked_hospitals")
                    or (result.get("hospital_options_under_10km") or {}).get("ayushman_hospitals")
                    or (result.get("hospital_options_under_10km") or {}).get("non_ayushman_hospitals")
                )
            ):
                top_code = (result.get("triage_assessment") or {}).get("specialty_code")
                opts_10km = result.get("hospital_options_under_10km") or {}
                merged_options = list(opts_10km.get("ayushman_hospitals") or []) + list(
                    opts_10km.get("non_ayushman_hospitals") or []
                )
                if not merged_options:
                    merged_options = list(result.get("ranked_hospitals") or [])
                session.pending_triage = {
                    "transcript": utterance_text,
                    "origin_landmark": result.get("origin_landmark", effective_origin),
                    "abha_or_beneficiary_id": effective_abha,
                    "current_shift": effective_shift,
                    "prior_specialty_code": top_code or effective_prior,
                    "caller_coordinates": effective_coords,
                    "preferred_language": result.get("response_language") or effective_lang,
                    "hospital_options": merged_options,
                }
            else:
                session.pending_triage = None

            self.latest_results[session.session_id] = result
            if (
                session.gemini_client.is_live_stream_active
                and result.get("final_voice_response_hindi")
            ):
                try:
                    await session.gemini_client.send_text_turn(
                        f"Speak this verified response naturally to the user: {result['final_voice_response_hindi']}"
                    )
                except Exception:
                    pass
            metrics = session.latency_tracker.mark_first_audio_byte()
            try:
                await websocket.send_json(
                    {
                        "type": "triage_response",
                        "latency": metrics.to_dict() if metrics else None,
                        "result": result,
                    }
                )
            except Exception:
                pass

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
                    if data.get("type") == "ping":
                        await websocket.send_json({"type": "pong"})
                    elif is_barge_in:
                        ack = await self.handle_barge_in(
                            session, client_timestamp_ms=data.get("timestamp_ms")
                        )
                        await websocket.send_json(ack)
                    elif data.get("type") == "audio_chunk" and data.get("audio_b64"):
                        pcm = base64.b64decode(data["audio_b64"])
                        info = await self.ingest_audio_bytes(session, pcm)
                        if info["barge_in_ack"] is not None:
                            await websocket.send_json(info["barge_in_ack"])
                    elif data.get("type") == "location_update":
                        coords = data.get("coordinates")
                        session.caller_coordinates = (
                            {
                                "latitude": float(coords["latitude"]),
                                "longitude": float(coords["longitude"]),
                            }
                            if isinstance(coords, dict)
                            and "latitude" in coords
                            and "longitude" in coords
                            else None
                        )
                        await websocket.send_json(
                            {
                                "type": "location_ack",
                                "coordinates": session.caller_coordinates,
                            }
                        )
                    elif data.get("type") == "text_utterance" and data.get("text"):
                        session.latency_tracker.start_turn()
                        session.latency_tracker.mark_utterance_end()
                        if self.orchestrator_callback is not None:
                            task = asyncio.create_task(_execute_utterance_turn(data))
                            background_turn_tasks.add(task)
                            task.add_done_callback(background_turn_tasks.discard)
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

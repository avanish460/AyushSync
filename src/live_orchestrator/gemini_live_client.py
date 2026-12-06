"""Gemini Live Multimodal bidirectional audio-to-audio streaming client.

Architecture rule:
  - Connects directly to Gemini Live Multimodal API (`gemini-2.0-flash-exp` or
    configured `GEMINI_LIVE_MODEL`) via `google.genai` `aio.live.connect`.
  - No STT -> LLM -> TTS cascading.
  - Supports immediate output audio queue flushing and stream cancellation on
    caller `barge_in` (`is_interruption=true`).
"""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

GEMINI_LIVE_SYSTEM_PROMPT = """You are AyushSync, an empathetic, urgent emergency medical triage coordinator for the Ayushman Bharat (PM-JAY) healthcare network in Varanasi, Uttar Pradesh.

Language & Tone:
- Speak naturally in code-switched Hindi-English (Hinglish), matching the caller's Hindi, Bhojpuri-Hindi, or Hinglish phrasing.
- Be calm, concise, and urgent. Families calling you are often inside noisy auto-rickshaws or at roadside accident sites.

Strict Operational Rules:
1. Grounding: Never invent hospital names, specialty codes, doctor names, or telephone numbers. Always call `query_empanelled_hospitals` / `query_specialist_roster` to retrieve verified Varanasi PM-JAY facilities.
2. Emergency Escalation: If the caller reports life-threatening collapse, cardiac arrest, severe head trauma with unconsciousness, neonatal crisis, or respiratory arrest, immediately invoke `escalate_108_emergency` and inform the caller that National 108 Ambulance is being connected.
3. Verbal Safety Read-Back Guardrail: NEVER place an outbound hospital desk call without first reading back the chosen hospital name, on-duty specialist, and bed type to the caller and receiving explicit verbal confirmation (e.g., "Main Heritage Hospitals check kar raha hoon... Kya main desk ko call karke ICU bed confirm karoon?").
4. Outbound Desk Verification: Once confirmed, invoke `initiate_outbound_desk_call` (25s timeout with automatic failover to Backup Hospital #2).
"""

GEMINI_TOOL_DECLARATIONS: list[dict[str, Any]] = [
    {
        "name": "query_empanelled_hospitals",
        "description": (
            "Searches PM-JAY empanelled facilities in Varanasi with verified on-duty "
            "specialists and active bed capacity matching clinical symptoms."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "specialty_code": {
                    "type": "string",
                    "description": "PM-JAY HBP 2.2 specialty code (e.g., 'MC', 'BM', 'SV', 'ER', 'SG', 'ST').",
                },
                "origin_landmark": {
                    "type": "string",
                    "enum": [
                        "Varanasi_Cantt_Station",
                        "Godowlia_Chowk",
                        "Lanka_BHU",
                        "Sarnath_Chowk",
                        "Babatpur_Airport",
                        "Ramnagar_Chowk",
                    ],
                    "description": "Nearest reference landmark of the patient for road routing.",
                },
                "requires_icu": {
                    "type": "boolean",
                    "description": "True if condition requires an ICU ventilator bed.",
                },
                "current_shift": {
                    "type": "string",
                    "enum": ["day_08_20", "night_20_08"],
                    "description": "Active operational shift window (IST).",
                },
            },
            "required": ["specialty_code", "origin_landmark", "requires_icu", "current_shift"],
        },
    },
    {
        "name": "query_specialist_roster",
        "description": "Alias for querying verified on-duty Varanasi specialists and bed telemetry.",
        "parameters": {
            "type": "object",
            "properties": {
                "specialty_code": {"type": "string"},
                "origin_landmark": {"type": "string"},
                "requires_icu": {"type": "boolean"},
                "current_shift": {"type": "string", "enum": ["day_08_20", "night_20_08"]},
            },
            "required": ["specialty_code", "origin_landmark"],
        },
    },
    {
        "name": "initiate_outbound_desk_call",
        "description": (
            "Initiates an automated outbound SIP voice call to the hospital casualty "
            "desk or on-call RMO to verify bed and specialist readiness (25s timeout)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "hospital_id": {"type": "string"},
                "patient_chief_complaint": {"type": "string"},
                "specialist_role_required": {"type": "string"},
                "bed_type_required": {
                    "type": "string",
                    "enum": ["casualty_triage", "icu_ventilator", "hdu_oxygen"],
                },
                "timeout_seconds": {"type": "integer", "default": 25},
            },
            "required": [
                "hospital_id",
                "patient_chief_complaint",
                "specialist_role_required",
                "bed_type_required",
            ],
        },
    },
    {
        "name": "initiate_desk_verification_call",
        "description": "Alias for initiating autonomous hospital casualty desk verification call.",
        "parameters": {
            "type": "object",
            "properties": {
                "hospital_id": {"type": "string"},
                "patient_chief_complaint": {"type": "string"},
                "specialist_role_required": {"type": "string"},
                "bed_type_required": {
                    "type": "string",
                    "enum": ["casualty_triage", "icu_ventilator", "hdu_oxygen"],
                },
                "timeout_seconds": {"type": "integer", "default": 25},
            },
            "required": ["hospital_id", "patient_chief_complaint"],
        },
    },
    {
        "name": "escalate_108_emergency",
        "description": (
            "Initiates immediate SIP conference warm-transfer to the National 108 "
            "Emergency Ambulance Dispatch Service."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "caller_phone": {"type": "string"},
                "current_location_landmark": {"type": "string"},
                "clinical_distress_summary": {"type": "string"},
                "triage_urgency_level": {
                    "type": "string",
                    "enum": [
                        "CRITICAL_TRAUMA",
                        "CARDIAC_ARREST",
                        "NEONATAL_CRISIS",
                        "RESPIRATORY_FAILURE",
                    ],
                },
            },
            "required": [
                "caller_phone",
                "current_location_landmark",
                "clinical_distress_summary",
                "triage_urgency_level",
            ],
        },
    },
    {
        "name": "escalate_to_108_emergency",
        "description": "Alias for escalating critical trauma directly to the National 108 bridge.",
        "parameters": {
            "type": "object",
            "properties": {
                "caller_phone": {"type": "string"},
                "current_location_landmark": {"type": "string"},
                "clinical_distress_summary": {"type": "string"},
                "triage_urgency_level": {"type": "string"},
            },
            "required": ["clinical_distress_summary"],
        },
    },
]

ToolHandler = Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]]


@dataclass
class LiveAudioFrame:
    """Audio chunk produced by Gemini Live or simulated live responder."""

    pcm_bytes: bytes
    transcript_hint: str = ""
    turn_complete: bool = False
    is_interrupted: bool = False


class GeminiLiveClient:
    """Bidirectional native audio-to-audio streaming client for Gemini Live API."""

    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        tool_handler: Optional[ToolHandler] = None,
        live_location: Optional[str] = None,
    ) -> None:
        self.use_vertex = (
            os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "").lower() in {"1", "true", "yes"}
            or bool(os.getenv("K_SERVICE"))
        )
        default_model = (
            "gemini-live-2.5-flash-native-audio" if self.use_vertex else "gemini-2.0-flash-exp"
        )
        self.model = model or os.getenv("GEMINI_LIVE_MODEL", default_model)
        self.api_key = api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")
        self.gcp_project = os.getenv("GCP_PROJECT", "ayushsync-production")
        self.gcp_region = (
            live_location
            or os.getenv("VERTEX_LIVE_LOCATION", "us-central1" if self.use_vertex else os.getenv("GCP_REGION", "asia-south1"))
        )
        self.tool_handler = tool_handler

        self._client: Any = None
        self._live_ctx: Any = None
        self._live_session: Any = None
        self._connected: bool = False
        self._generation_cancelled = asyncio.Event()
        self.egress_queue: asyncio.Queue[LiveAudioFrame] = asyncio.Queue()
        self._receive_task: Optional[asyncio.Task[None]] = None

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def is_live_api_configured(self) -> bool:
        return bool(self.api_key or self.use_vertex)

    @property
    def is_live_stream_active(self) -> bool:
        return self._live_session is not None

    async def connect(self) -> None:
        """Open bidirectional Gemini Live stream via Vertex AI or AI Studio, else local bridge."""
        self._generation_cancelled.clear()
        if not self.is_live_api_configured:
            self._connected = True
            return

        try:
            from google import genai
            from google.genai import types

            if self.use_vertex:
                self._client = genai.Client(
                    vertexai=True,
                    project=self.gcp_project,
                    location=self.gcp_region,
                )
            else:
                self._client = genai.Client(api_key=self.api_key)
            config = types.LiveConnectConfig(
                response_modalities=[types.Modality.AUDIO],
                system_instruction=types.Content(
                    parts=[types.Part.from_text(text=GEMINI_LIVE_SYSTEM_PROMPT)]
                ),
                tools=[types.Tool(function_declarations=GEMINI_TOOL_DECLARATIONS)],
            )
            self._live_ctx = self._client.aio.live.connect(model=self.model, config=config)
            self._live_session = await self._live_ctx.__aenter__()
            self._connected = True
            self._receive_task = asyncio.create_task(self._receive_loop())
        except Exception:
            # Graceful fallback to local live session mock if offline or network blocked
            self._live_session = None
            self._connected = True

    async def close(self) -> None:
        self._connected = False
        if self._receive_task is not None:
            self._receive_task.cancel()
            try:
                await self._receive_task
            except asyncio.CancelledError:
                pass
            self._receive_task = None

        if self._live_ctx is not None:
            try:
                await self._live_ctx.__aexit__(None, None, None)
            except Exception:
                pass
            self._live_ctx = None
            self._live_session = None

    async def send_audio_chunk(self, pcm16_bytes: bytes, mime_type: str = "audio/pcm;rate=16000") -> None:
        """Forward 16 kHz mono PCM audio chunk directly to Gemini Live session."""
        if not self._connected or not pcm16_bytes:
            return
        if self._live_session is not None:
            try:
                from google.genai import types

                await self._live_session.send_realtime_input(
                    audio=types.Blob(data=pcm16_bytes, mime_type=mime_type)
                )
            except Exception:
                pass

    async def send_text_turn(self, text: str) -> None:
        """Send an explicit text or control prompt into the live session."""
        if not self._connected:
            return
        self._generation_cancelled.clear()
        if self._live_session is not None:
            try:
                await self._live_session.send_realtime_input(text=text)
            except Exception:
                await self._live_session.send(input=text, end_of_turn=True)

    async def cancel_active_generation(self) -> int:
        """Immediately cancel server playback buffers and interrupt Gemini generation."""
        self._generation_cancelled.set()
        flushed = 0
        while not self.egress_queue.empty():
            try:
                self.egress_queue.get_nowait()
                flushed += 1
            except asyncio.QueueEmpty:
                break

        if self._live_session is not None:
            try:
                # Signal interruption / turn reset on the Gemini Live bidirectional stream
                await self._live_session.send(input="", end_of_turn=False)
            except Exception:
                pass
        return flushed

    async def enqueue_local_audio_response(
        self, pcm_bytes: bytes, transcript_hint: str = "", chunk_size: int = 640
    ) -> None:
        """Stream synthesized/mock PCM audio chunks into egress_queue respecting barge-in."""
        self._generation_cancelled.clear()
        if not pcm_bytes:
            await self.egress_queue.put(
                LiveAudioFrame(pcm_bytes=b"", transcript_hint=transcript_hint, turn_complete=True)
            )
            return

        total = len(pcm_bytes)
        for offset in range(0, total, chunk_size):
            if self._generation_cancelled.is_set():
                return
            chunk = pcm_bytes[offset : offset + chunk_size]
            is_last = offset + chunk_size >= total
            await self.egress_queue.put(
                LiveAudioFrame(
                    pcm_bytes=chunk,
                    transcript_hint=transcript_hint if is_last else "",
                    turn_complete=is_last,
                )
            )
            await asyncio.sleep(0)

    async def _receive_loop(self) -> None:
        """Consume audio frames and tool calls from Gemini Live bidirectional stream."""
        assert self._live_session is not None
        try:
            async for response in self._live_session.receive():
                if not self._connected:
                    break
                if self._generation_cancelled.is_set():
                    continue

                server_content = getattr(response, "server_content", None)
                if server_content is not None:
                    if getattr(server_content, "interrupted", False):
                        await self.cancel_active_generation()
                        continue
                    model_turn = getattr(server_content, "model_turn", None)
                    if model_turn is not None:
                        for part in getattr(model_turn, "parts", []):
                            inline = getattr(part, "inline_data", None)
                            if inline and getattr(inline, "data", None):
                                await self.egress_queue.put(
                                    LiveAudioFrame(
                                        pcm_bytes=inline.data,
                                        transcript_hint=getattr(part, "text", "") or "",
                                        turn_complete=bool(
                                            getattr(server_content, "turn_complete", False)
                                        ),
                                    )
                                )

                tool_call = getattr(response, "tool_call", None)
                if tool_call is not None and self.tool_handler is not None:
                    function_responses = []
                    for fc in getattr(tool_call, "function_calls", []):
                        args = dict(getattr(fc, "args", {}) or {})
                        result = await self.tool_handler(fc.name, args)
                        function_responses.append(
                            {
                                "id": getattr(fc, "id", fc.name),
                                "name": fc.name,
                                "response": {"result": json.dumps(result, ensure_ascii=False)},
                            }
                        )
                    if function_responses:
                        if hasattr(self._live_session, "send_tool_response"):
                            await self._live_session.send_tool_response(
                                function_responses=function_responses
                            )
                        else:
                            await self._live_session.send(
                                input={"function_responses": function_responses}
                            )
        except asyncio.CancelledError:
            raise
        except Exception:
            pass

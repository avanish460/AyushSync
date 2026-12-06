"""FastAPI application entrypoint for AyushSync Emergency Voice Orchestrator."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional
from urllib.parse import parse_qs

import uvicorn
from fastapi import FastAPI, HTTPException, Request, WebSocket
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

from src.adk_agents.agent1_triage import Agent1Triage
from src.adk_agents.state_machine import AyushSyncOrchestrator
from src.live_orchestrator.latency_tracker import SessionCostLedger
from src.live_orchestrator.session_manager import (
    SessionManager,
    classify_confirmation_utterance,
    match_selected_hospital,
)
from src.services.conversational_brain import ConversationalBrain
from src.services.firestore_service import FirestoreService

app = FastAPI(
    title="AyushSync Core",
    description=(
        "Autonomous Hindi/Hinglish emergency voice triage & PM-JAY bed verification "
        "orchestrator for Varanasi."
    ),
    version="1.0.0",
)

firestore_service = FirestoreService()
orchestrator = AyushSyncOrchestrator(firestore_service=firestore_service)
brain = ConversationalBrain(orchestrator=orchestrator)
rest_histories: dict[str, list[dict[str, str]]] = {}
rest_pending_triage: dict[str, dict[str, Any]] = {}
rest_pending_location: dict[str, dict[str, Any]] = {}
session_manager = SessionManager(
    firestore_service=firestore_service,
    orchestrator_callback=orchestrator.run_triage,
    tool_handler=orchestrator.handle_gemini_tool_call,
    conversational_brain=brain,
)


class TriageTurnRequest(BaseModel):
    session_id: str = Field(default="sess_vns_api_01")
    transcript: str
    origin_landmark: str = Field(default="Varanasi_Cantt_Station")
    caller_phone: str = Field(default="+91-9000010001")
    user_confirmed_outbound: bool = Field(default=False)
    abha_or_beneficiary_id: Optional[str] = Field(default=None)
    prior_specialty_code: Optional[str] = Field(default=None)
    current_shift: Optional[str] = Field(default=None)
    caller_coordinates: Optional[dict[str, float]] = Field(default=None)
    simulated_desk_outcomes: Optional[dict[str, str]] = Field(default=None)
    preferred_language: Optional[str] = Field(default=None)
    location_required: bool = Field(default=False)
    selected_hospital_id: Optional[str] = Field(default=None)


class HospitalQueryRequest(BaseModel):
    specialty_code: str
    origin_landmark: str = Field(default="Varanasi_Cantt_Station")
    requires_icu: bool = Field(default=True)
    current_shift: Optional[str] = Field(default=None)
    caller_coordinates: Optional[dict[str, float]] = Field(default=None)


class Emergency108Request(BaseModel):
    caller_phone: str = Field(default="+91-9000010001")
    current_location_landmark: str = Field(default="Lanka_BHU")
    clinical_distress_summary: str
    triage_urgency_level: str = Field(default="CRITICAL_TRAUMA")
    coordinates: Optional[dict[str, float]] = Field(default=None)


WEB_UI_PATH = Path(__file__).resolve().parent / "src" / "web_ui" / "index.html"

FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
    '<rect width="64" height="64" rx="16" fill="#0f52ba"/>'
    '<path d="M27 16h10v11h11v10H37v11H27V37H16V27h11z" fill="#ffffff"/>'
    '</svg>'
)


def _sync_public_base_url(headers: Any) -> None:
    """Auto-bind PUBLIC_BASE_URL from Cloud Run / ngrok proxy headers if not pinned."""
    if orchestrator.agent3.public_base_url:
        return
    host = (headers.get("x-forwarded-host") or headers.get("host") or "").strip()
    if not host or host.startswith(("127.0.0.1", "localhost", "0.0.0.0", "testserver")):
        return
    proto = (headers.get("x-forwarded-proto") or "https").split(",")[0].strip()
    orchestrator.agent3.public_base_url = f"{proto}://{host}".rstrip("/")


@app.get("/", include_in_schema=False)
async def web_demo_ui(request: Request) -> FileResponse:
    _sync_public_base_url(request.headers)
    return FileResponse(WEB_UI_PATH, media_type="text/html")


@app.get("/favicon.ico", include_in_schema=False)
async def favicon() -> Response:
    return Response(content=FAVICON_SVG, media_type="image/svg+xml")


@app.get("/manifest.webmanifest", include_in_schema=False)
async def web_manifest() -> JSONResponse:
    return JSONResponse(
        content={
            "name": "AyushSync Emergency Triage",
            "short_name": "AyushSync",
            "description": "Varanasi PM-JAY bilingual emergency voice triage and hospital bed booking.",
            "start_url": "/",
            "display": "standalone",
            "background_color": "#0f52ba",
            "theme_color": "#0f52ba",
            "icons": [{"src": "/favicon.ico", "sizes": "64x64", "type": "image/svg+xml"}],
        },
        media_type="application/manifest+json",
    )


@app.get("/health")
async def health_check() -> dict[str, Any]:
    use_vertex = os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "").lower() in {"1", "true", "yes"} or bool(os.getenv("K_SERVICE"))
    return {
        "status": "healthy",
        "service": "ayushsync-core",
        "region": os.getenv("GCP_REGION", "asia-south1"),
        "vertex_live_location": os.getenv("VERTEX_LIVE_LOCATION", "us-central1" if use_vertex else "asia-south1"),
        "vertex_text_location": os.getenv("VERTEX_TEXT_LOCATION", "global"),
        "firestore_local_mode": firestore_service.is_local_mode,
        "vertex_ai_enabled": use_vertex,
        "gemini_live_model": os.getenv(
            "GEMINI_LIVE_MODEL",
            "gemini-live-2.5-flash-native-audio" if use_vertex else "gemini-2.0-flash-exp",
        ),
        "gemini_text_model": os.getenv("GEMINI_TEXT_MODEL", "gemini-2.5-flash"),
        "public_webhook_ready": bool(orchestrator.agent3.public_base_url),
        "unit_cost_baseline_inr": SessionCostLedger().breakdown_inr(),
    }


@app.post("/api/v1/triage/turn")
async def run_triage_turn(req: TriageTurnRequest, request: Request) -> dict[str, Any]:
    _sync_public_base_url(request.headers)
    hist = rest_histories.setdefault(req.session_id, [])
    pending = rest_pending_triage.get(req.session_id)
    effective_transcript = req.transcript
    confirmed_flag = bool(req.user_confirmed_outbound)
    effective_origin = req.origin_landmark
    effective_abha = req.abha_or_beneficiary_id
    effective_shift = req.current_shift
    effective_prior = req.prior_specialty_code
    effective_coords = req.caller_coordinates
    effective_lang = req.preferred_language
    selected_hospital_id = req.selected_hospital_id

    pending_loc = rest_pending_location.get(req.session_id)
    if pending_loc is not None:
        extracted_lm = Agent1Triage.extract_origin_landmark(req.transcript, "")
        if req.origin_landmark or extracted_lm or req.caller_coordinates:
            rest_pending_location.pop(req.session_id, None)
            if extracted_lm and not req.origin_landmark:
                effective_origin = extracted_lm
            effective_transcript = f"{pending_loc['transcript']} ({req.transcript})"
            effective_abha = effective_abha or pending_loc.get("abha_or_beneficiary_id")
            effective_shift = effective_shift or pending_loc.get("current_shift")
            effective_prior = effective_prior or pending_loc.get("prior_specialty_code")
            effective_lang = effective_lang or pending_loc.get("preferred_language")

    if pending and not confirmed_flag:
        matched_hid = selected_hospital_id or match_selected_hospital(
            req.transcript, pending.get("hospital_options", [])
        )
        if matched_hid:
            selected_hospital_id = matched_hid
            confirmed_flag = True
            effective_transcript = pending["transcript"]
            effective_origin = pending.get("origin_landmark", effective_origin)
            effective_abha = effective_abha or pending.get("abha_or_beneficiary_id")
            effective_shift = effective_shift or pending.get("current_shift")
            effective_prior = effective_prior or pending.get("prior_specialty_code")
            effective_coords = effective_coords or pending.get("caller_coordinates")
            effective_lang = effective_lang or pending.get("preferred_language")
        else:
            intent = classify_confirmation_utterance(req.transcript)
            if intent == "confirm":
                confirmed_flag = True
                effective_transcript = pending["transcript"]
                effective_origin = pending.get("origin_landmark", effective_origin)
                effective_abha = effective_abha or pending.get("abha_or_beneficiary_id")
                effective_shift = effective_shift or pending.get("current_shift")
                effective_prior = effective_prior or pending.get("prior_specialty_code")
                effective_coords = effective_coords or pending.get("caller_coordinates")
                effective_lang = effective_lang or pending.get("preferred_language")
            elif intent == "cancel":
                rest_pending_triage.pop(req.session_id, None)
                cancel_msg = (
                    "Theek hai, maine hospital desk call cancel kar diya hai. "
                    "Aap naye lakshan ya dusra hospital bata sakte hain."
                )
                hist.append({"role": "user", "text": req.transcript})
                hist.append({"role": "assistant", "text": cancel_msg})
                cancel_res = {
                    "session_id": req.session_id,
                    "current_state": "CONFIRMATION_CANCELLED",
                    "state_trace": ["SPOKEN_CONFIRMATION", "CONFIRMATION_CANCELLED"],
                    "final_voice_response_hindi": cancel_msg,
                    "ranked_hospitals": [],
                }
                session_manager.latest_results[req.session_id] = cancel_res
                return cancel_res

    result = await brain.handle_turn(
        session_id=req.session_id,
        user_text=effective_transcript,
        history=hist,
        origin_landmark=effective_origin,
        caller_phone=req.caller_phone,
        user_confirmed_outbound=confirmed_flag,
        abha_or_beneficiary_id=effective_abha,
        prior_specialty_code=effective_prior,
        current_shift=effective_shift,
        simulated_desk_outcomes=req.simulated_desk_outcomes,
        caller_coordinates=effective_coords,
        preferred_language=effective_lang,
        location_required=req.location_required,
        selected_hospital_id=selected_hospital_id,
    )
    if result.get("current_state") == "REQUIRE_LOCATION":
        rest_pending_location[req.session_id] = {
            "transcript": req.transcript,
            "abha_or_beneficiary_id": effective_abha,
            "current_shift": effective_shift,
            "prior_specialty_code": (result.get("triage_assessment") or {}).get("specialty_code") or effective_prior,
            "preferred_language": result.get("response_language") or effective_lang,
        }
    else:
        rest_pending_location.pop(req.session_id, None)

    if (
        result.get("current_state") == "SPOKEN_CONFIRMATION"
        and (
            result.get("ranked_hospitals")
            or (result.get("hospital_options_under_10km") or {}).get("ayushman_hospitals")
            or (result.get("hospital_options_under_10km") or {}).get("non_ayushman_hospitals")
        )
    ):
        ta = result.get("triage_assessment") or {}
        opts_10km = result.get("hospital_options_under_10km") or {}
        merged_options = list(opts_10km.get("ayushman_hospitals") or []) + list(
            opts_10km.get("non_ayushman_hospitals") or []
        )
        if not merged_options:
            merged_options = list(result.get("ranked_hospitals") or [])
        rest_pending_triage[req.session_id] = {
            "transcript": effective_transcript,
            "origin_landmark": result.get("origin_landmark", effective_origin),
            "abha_or_beneficiary_id": effective_abha,
            "current_shift": effective_shift,
            "prior_specialty_code": ta.get("specialty_code") or effective_prior,
            "caller_coordinates": effective_coords,
            "preferred_language": result.get("response_language") or effective_lang,
            "hospital_options": merged_options,
        }
    else:
        rest_pending_triage.pop(req.session_id, None)

    session_manager.latest_results[req.session_id] = result
    hist.append({"role": "user", "text": req.transcript})
    hist.append({"role": "assistant", "text": result.get("final_voice_response_hindi", "")})
    if len(hist) > 20:
        rest_histories[req.session_id] = hist[-20:]
    return result


@app.post("/api/v1/hospitals/query")
async def query_hospitals(req: HospitalQueryRequest) -> dict[str, Any]:
    return await orchestrator.handle_gemini_tool_call(
        "query_empanelled_hospitals", req.model_dump()
    )


@app.post("/api/v1/emergency/108")
async def trigger_emergency_108(req: Emergency108Request) -> dict[str, Any]:
    return await orchestrator.handle_gemini_tool_call(
        "escalate_108_emergency", req.model_dump()
    )


@app.post("/api/v1/telephony/twilio/voice", include_in_schema=False)
async def twilio_voice_webhook(call_id: str = "") -> Response:
    session = orchestrator.agent3.active_twilio_calls.get(call_id)
    if session is None:
        xml = '<Response><Say language="hi-IN">Dhanyawad, call samapt ho chuka hai.</Say><Hangup/></Response>'
    else:
        xml = orchestrator.agent3.build_opening_twiml(session)
    return Response(content=xml, media_type="application/xml")


@app.post("/api/v1/telephony/twilio/turn", include_in_schema=False)
async def twilio_turn_webhook(request: Request, call_id: str = "") -> Response:
    raw_body = (await request.body()).decode("utf-8", errors="ignore")
    form = parse_qs(raw_body)
    speech_result = (form.get("SpeechResult") or [""])[0]
    digits = (form.get("Digits") or [""])[0]
    xml = await orchestrator.agent3.aprocess_twilio_desk_turn(
        call_id=call_id, speech_result=speech_result, digits=digits
    )
    return Response(content=xml, media_type="application/xml")


@app.post("/api/v1/telephony/twilio/status", include_in_schema=False)
async def twilio_status_webhook(request: Request, call_id: str = "") -> dict[str, str]:
    raw_body = (await request.body()).decode("utf-8", errors="ignore")
    form = parse_qs(raw_body)
    call_status = (form.get("CallStatus") or [""])[0]
    orchestrator.agent3.handle_twilio_status_callback(call_id=call_id, call_status=call_status)
    return {"status": "ok"}


@app.get("/api/v1/sessions/{session_id}/latest")
async def get_latest_session_result(session_id: str) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "in_progress": session_id in session_manager.in_flight_calls,
        "result": session_manager.latest_results.get(session_id),
    }


@app.get("/api/v1/sessions/{session_id}/telemetry")
async def get_session_telemetry(session_id: str) -> dict[str, Any]:
    session = session_manager.sessions.get(session_id)
    if session is not None:
        return session.latency_tracker.summary()
    saved = await firestore_service.load_session_state(session_id)
    if saved is not None:
        return saved.get("latency_summary", saved)
    raise HTTPException(status_code=404, detail=f"Session {session_id} not found")


@app.websocket("/ws/voice-triage")
async def websocket_voice_triage(websocket: WebSocket) -> None:
    _sync_public_base_url(websocket.headers)
    await session_manager.handle_websocket(websocket)


@app.websocket("/ws/voice-triage/{session_id}")
async def websocket_voice_triage_session(websocket: WebSocket, session_id: str) -> None:
    _sync_public_base_url(websocket.headers)
    await session_manager.handle_websocket(websocket, session_id=session_id)


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8080"))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)

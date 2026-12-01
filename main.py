"""FastAPI application entrypoint for AyushSync Emergency Voice Orchestrator."""

from __future__ import annotations

import os
from typing import Any, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket
from pydantic import BaseModel, Field

from src.adk_agents.state_machine import AyushSyncOrchestrator
from src.live_orchestrator.latency_tracker import SessionCostLedger
from src.live_orchestrator.session_manager import SessionManager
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
session_manager = SessionManager(
    firestore_service=firestore_service,
    orchestrator_callback=orchestrator.run_triage,
    tool_handler=orchestrator.handle_gemini_tool_call,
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
    simulated_desk_outcomes: Optional[dict[str, str]] = Field(default=None)


class HospitalQueryRequest(BaseModel):
    specialty_code: str
    origin_landmark: str = Field(default="Varanasi_Cantt_Station")
    requires_icu: bool = Field(default=True)
    current_shift: Optional[str] = Field(default=None)


class Emergency108Request(BaseModel):
    caller_phone: str = Field(default="+91-9000010001")
    current_location_landmark: str = Field(default="Lanka_BHU")
    clinical_distress_summary: str
    triage_urgency_level: str = Field(default="CRITICAL_TRAUMA")


@app.get("/health")
async def health_check() -> dict[str, Any]:
    return {
        "status": "healthy",
        "service": "ayushsync-core",
        "region": os.getenv("GCP_REGION", "asia-south1"),
        "firestore_local_mode": firestore_service.is_local_mode,
        "gemini_live_model": os.getenv("GEMINI_LIVE_MODEL", "gemini-2.0-flash-exp"),
        "unit_cost_baseline_inr": SessionCostLedger().breakdown_inr(),
    }


@app.post("/api/v1/triage/turn")
async def run_triage_turn(req: TriageTurnRequest) -> dict[str, Any]:
    return await orchestrator.run_triage(
        session_id=req.session_id,
        transcript=req.transcript,
        origin_landmark=req.origin_landmark,
        caller_phone=req.caller_phone,
        user_confirmed_outbound=req.user_confirmed_outbound,
        abha_or_beneficiary_id=req.abha_or_beneficiary_id,
        prior_specialty_code=req.prior_specialty_code,
        current_shift=req.current_shift,
        simulated_desk_outcomes=req.simulated_desk_outcomes,
    )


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
    await session_manager.handle_websocket(websocket)


@app.websocket("/ws/voice-triage/{session_id}")
async def websocket_voice_triage_with_id(websocket: WebSocket, session_id: str) -> None:
    await session_manager.handle_websocket(websocket, session_id=session_id)


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8080"))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)

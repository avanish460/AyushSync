"""End-to-end verification tests across Phases 1-6 of AyushSync."""

from __future__ import annotations

import time
import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from main import app
from scripts.run_benchmark_eval import synthesize_noise_profile, synthesize_speech_burst
from scripts.seed_firestore import build_collections
from src.adk_agents.agent3_outbound_desk import Agent3OutboundDesk
from src.adk_agents.state_machine import AyushSyncOrchestrator
from src.audio_edge.noise_filter import AudioNoiseFilter
from src.audio_edge.vad_bargein import VADBargeInDetector
from src.services.firestore_service import FirestoreService, mask_abha


@pytest.fixture(autouse=True)
def _disable_live_twilio_in_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TWILIO_ACCOUNT_SID", raising=False)
    monkeypatch.delenv("TWILIO_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("TWILIO_FROM_NUMBER", raising=False)
    monkeypatch.setattr("main.orchestrator.agent3.twilio_account_sid", "")


def test_phase1_firestore_hydration_counts() -> None:
    cols = build_collections()
    assert len(cols["hospitals"]) == 25
    assert len(cols["duty_rosters"]) == 252
    assert len(cols["hbp_packages"]) == 26
    assert len(cols["beneficiaries"]) == 30
    assert len(cols["routing_matrix"]) == 150
    assert len(cols["bed_telemetry"]) == 25
    assert len(cols["telephony_registry"]) == 18
    assert cols["hospitals"]["HOSP9G13786"]["hospital_name"] == "Sir Sunderlal Hospital (IMS, BHU)"


def test_phase2_noise_filter_snr_and_bandpass() -> None:
    nf = AudioNoiseFilter(sample_rate_hz=16000)
    noise = synthesize_noise_profile("auto_rickshaw_68db", duration_sec=0.5)
    for off in range(0, len(noise), 320):
        nf.process_samples(noise[off : off + 320])

    speech = synthesize_speech_burst(duration_sec=0.2, rms=0.20)
    mixed = np.clip(noise[: len(speech)] + speech, -1.0, 1.0)
    for off in range(0, len(mixed), 320):
        nf.process_samples(mixed[off : off + 320])

    assert nf.telemetry.estimated_snr_db > 18.0


def test_phase2_vad_barge_in_cutoff_under_50ms() -> None:
    muted_flag = {"muted": False}

    def _on_mute() -> None:
        muted_flag["muted"] = True

    vad = VADBargeInDetector(
        session_id="sess_test_vad",
        sample_rate_hz=16000,
        frame_duration_ms=20,
        rms_threshold=0.035,
        consecutive_frames_required=3,
        on_local_mute=_on_mute,
    )
    vad.set_agent_playing(True)

    speech_frame = synthesize_speech_burst(duration_sec=0.02, rms=0.15)
    barge_event = None
    for _ in range(3):
        res = vad.process_frame(speech_frame)
        if res.barge_in_event is not None:
            barge_event = res.barge_in_event

    assert muted_flag["muted"] is True
    assert barge_event is not None
    payload = barge_event.to_control_payload()
    assert payload["event"] == "barge_in"
    assert payload["is_interruption"] is True
    assert barge_event.mute_executed_ms < 50.0
    assert barge_event.detection_latency_ms < 250.0


@pytest.mark.asyncio
async def test_phase4_verbal_readback_guardrail_and_alpha_handover() -> None:
    fs = FirestoreService(use_local=True)
    orch = AyushSyncOrchestrator(firestore_service=fs, desk_timeout_seconds=0.05)

    # Step 1: Without user confirmation, stops at SPOKEN_CONFIRMATION
    pre_confirm = await orch.run_triage(
        session_id="sess_alpha_1",
        transcript="Mere papa ko achanak sine mein dard ho raha hai aur bahut ghabrahat ho rahi hai, pasina bhi aa raha hai!",
        origin_landmark="Varanasi_Cantt_Station",
        user_confirmed_outbound=False,
        abha_or_beneficiary_id="SYN_BEN_001",
        current_shift="night_20_08",
    )
    assert pre_confirm["current_state"] == "SPOKEN_CONFIRMATION"
    assert pre_confirm["triage_assessment"]["specialty_code"] == "MC"
    assert len(pre_confirm["ranked_hospitals"]) == 3
    assert "kya main desk ko call" in pre_confirm["readback_prompt_hindi"].lower()

    # Step 2: With user confirmation, completes desk verification, bed reservation, and handover
    before_beds = await fs.get_bed_telemetry(pre_confirm["ranked_hospitals"][0]["hospital_id"])
    assert before_beds is not None
    avail_before = before_beds["icu_ventilator_beds"]["available"]

    confirmed = await orch.run_triage(
        session_id="sess_alpha_2",
        transcript="Mere papa ko achanak sine mein dard ho raha hai aur bahut ghabrahat ho rahi hai, pasina bhi aa raha hai!",
        origin_landmark="Varanasi_Cantt_Station",
        user_confirmed_outbound=True,
        abha_or_beneficiary_id="99000010012001",
        current_shift="night_20_08",
    )
    assert confirmed["current_state"] == "HANDOVER_PREAUTH"
    handover = confirmed["preauth_handover"]
    assert handover["preauth_token"].startswith("PMJ-VNS-")
    assert handover["abha_masked"] == mask_abha("99000010012001")
    assert handover["bed_reserved"] is True
    assert handover["remaining_beds_of_type"] == avail_before - 1


@pytest.mark.asyncio
async def test_phase4_failover_on_timeout_and_all_fail_cmo() -> None:
    fs = FirestoreService(use_local=True)
    orch = AyushSyncOrchestrator(firestore_service=fs, desk_timeout_seconds=0.05)

    ranked = await orch.agent2.find_top_hospitals(
        specialty_code="MC",
        origin_landmark="Varanasi_Cantt_Station",
        requires_icu=True,
        current_shift="night_20_08",
    )
    assert len(ranked) == 3

    # Hospital #1 times out, Hospital #2 confirms
    failover = await orch.agent3.verify_with_failover(
        ranked_hospitals=ranked,
        chief_complaint="Cardiology",
        required_bed_type="icu_ventilator",
        simulated_outcomes={
            ranked[0].hospital_id: "TIMEOUT_NO_ANSWER",
            ranked[1].hospital_id: "CONFIRMED_AVAILABLE",
        },
    )
    assert failover.verified is True
    assert failover.confirmed_hospital is not None
    assert failover.confirmed_hospital.hospital_id == ranked[1].hospital_id
    assert failover.attempts[0].parsed_outcome == "TIMEOUT_NO_ANSWER"
    assert len(orch.messaging.sent_ledger) >= 1  # RMO timeout alert dispatched

    # All 3 hospitals reject -> DISTRICT_CONTROL_ROOM escalation
    all_fail = await orch.run_triage(
        session_id="sess_all_fail",
        transcript="Chhati mein teekha dard aur ghabrahat hai",
        origin_landmark="Varanasi_Cantt_Station",
        user_confirmed_outbound=True,
        current_shift="night_20_08",
        simulated_desk_outcomes={h.hospital_id: "REJECTED_CAPACITY_FULL" for h in ranked},
    )
    assert all_fail["current_state"] == "DISTRICT_CONTROL_ROOM"
    assert all_fail["district_escalation"]["emergency_108_backup"]["escalated"] is True


@pytest.mark.asyncio
async def test_phase4_beta_polytrauma_108_and_cantt_override() -> None:
    fs = FirestoreService(use_local=True)
    orch = AyushSyncOrchestrator(firestore_service=fs, desk_timeout_seconds=0.05)

    # VT_003 triggers immediate 108 bridge
    esc = await orch.run_triage(
        session_id="sess_beta_1",
        transcript="Yahan Lanka road pe bike accident hua hai, sir se khoon beh raha hai aur behosh ho gaye hain!",
        origin_landmark="Lanka_BHU",
        current_shift="night_20_08",
    )
    assert esc["current_state"] == "EMERGENCY_108_BRIDGE"
    assert esc["emergency_escalation"]["toll_free_pstn"] == "108"

    # VT_015 Cantt override locates Laxmi Hospital near Cantt
    override = await orch.run_triage(
        session_id="sess_beta_2",
        transcript="Ek second suniye, BHU bahut door padega traffic mein, Cantt ke paas wala hospital bataiye!",
        origin_landmark="Lanka_BHU",
        prior_specialty_code="ST",
        user_confirmed_outbound=False,
        current_shift="night_20_08",
    )
    assert override["origin_landmark"] == "Varanasi_Cantt_Station"
    assert any("Laxmi" in h["hospital_name"] for h in override["ranked_hospitals"])


def _recv_ws_triage(ws: Any) -> dict[str, Any]:
    """Receive the next triage/control payload, skipping async live audio/status frames."""
    msg = ws.receive_json()
    while msg.get("type") in {"call_status", "heartbeat", "audio_egress", "latency_telemetry"}:
        msg = ws.receive_json()
    return msg


def test_phase3_fastapi_health_and_websocket_barge_in() -> None:
    client = TestClient(app)
    ui = client.get("/")
    assert ui.status_code == 200
    assert "AyushSync Live Voice" in ui.text

    health = client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "healthy"
    assert body["unit_cost_baseline_inr"]["total_cost_inr"] < 5.0

    with client.websocket_connect("/ws/voice-triage/sess_ws_01") as ws:
        ready = ws.receive_json()
        assert ready["type"] == "session_ready"
        assert ready["jitter_buffer_ms"] == 40

        ws.send_json(
            {
                "type": "text_utterance",
                "text": "Mere papa ko achanak sine mein dard ho raha hai",
                "origin_landmark": "Varanasi_Cantt_Station",
                "current_shift": "night_20_08",
                "user_confirmed_outbound": False,
            }
        )
        triage_msg = _recv_ws_triage(ws)
        assert triage_msg["type"] == "triage_response"
        assert triage_msg["result"]["current_state"] == "SPOKEN_CONFIRMATION"
        assert triage_msg["result"]["triage_assessment"]["specialty_code"] == "MC"

        # Voice/text confirmation on subsequent turn proceeds to HANDOVER_PREAUTH
        ws.send_json({"type": "text_utterance", "text": "Haan, call karo"})
        confirmed_msg = _recv_ws_triage(ws)
        assert confirmed_msg["type"] == "triage_response"
        assert confirmed_msg["result"]["current_state"] == "HANDOVER_PREAUTH"
        assert confirmed_msg["result"]["preauth_handover"]["preauth_token"].startswith("PMJ-VNS-")

        # Cancel flow on a new SPOKEN_CONFIRMATION turn
        ws.send_json(
            {
                "type": "text_utterance",
                "text": "Chhati mein teekha dard aur ghabrahat hai",
                "origin_landmark": "Varanasi_Cantt_Station",
                "current_shift": "night_20_08",
            }
        )
        pending_msg = _recv_ws_triage(ws)
        assert pending_msg["result"]["current_state"] == "SPOKEN_CONFIRMATION"

        ws.send_json({"type": "text_utterance", "text": "Nahi, cancel karo"})
        cancelled_msg = _recv_ws_triage(ws)
        assert cancelled_msg["result"]["current_state"] == "CONFIRMATION_CANCELLED"

        ws.send_json(
            {
                "type": "control",
                "action": "barge_in",
                "is_interruption": True,
                "timestamp_ms": int(time.time() * 1000) - 20,
            }
        )
        ack = _recv_ws_triage(ws)
        assert ack["event"] == "playback_flushed"
        assert ack["cutoff_ms"] < 250.0


@pytest.mark.asyncio
async def test_phase4_twilio_outbound_call_with_test_phone_override() -> None:
    fs = FirestoreService(use_local=True)
    orch = AyushSyncOrchestrator(firestore_service=fs, desk_timeout_seconds=10.0)
    ranked = await orch.agent2.find_top_hospitals(
        specialty_code="MC",
        origin_landmark="Varanasi_Cantt_Station",
        requires_icu=True,
        current_shift="night_20_08",
    )

    captured: dict[str, str] = {}

    def _mock_twilio_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path.endswith("/Calls.json"):
            body = request.content.decode("utf-8")
            captured["post_body"] = body
            return httpx.Response(201, json={"sid": "CA1234567890abcdef", "status": "completed"})
        return httpx.Response(200, json={"sid": "CA1234567890abcdef", "status": "completed"})

    desk = Agent3OutboundDesk(
        firestore_service=fs,
        timeout_seconds=10.0,
        twilio_account_sid="AC_TEST_SID",
        twilio_auth_token="test_auth_token",
        twilio_from_number="+15550001111",
        test_target_phone="+919118511165",
        http_transport=httpx.MockTransport(_mock_twilio_handler),
    )

    res = await desk.verify_with_failover(
        ranked_hospitals=ranked,
        chief_complaint="Cardiology",
        required_bed_type="icu_ventilator",
    )
    assert res.verified is True
    assert res.attempts[0].target_phone == "+919118511165"
    assert res.confirmation_token == "TWL-abcdef-LOCK"
    assert "%2B919118511165" in captured["post_body"]
    assert "Twiml=" in captured["post_body"]


@pytest.mark.asyncio
async def test_phase4_live_gps_coordinates_ranking_and_maps_route() -> None:
    fs = FirestoreService(use_local=True)
    orch = AyushSyncOrchestrator(firestore_service=fs, desk_timeout_seconds=0.05)

    # Caller GPS right outside IMS BHU / Lanka (25.2745, 82.9996)
    bhu_gps = {"latitude": 25.2745, "longitude": 82.9996}
    res = await orch.run_triage(
        session_id="sess_gps_01",
        transcript="Mere papa ko achanak sine mein dard ho raha hai aur pasina aa raha hai",
        user_confirmed_outbound=True,
        abha_or_beneficiary_id="99000010012001",
        current_shift="night_20_08",
        caller_coordinates=bhu_gps,
    )
    assert res["current_state"] == "HANDOVER_PREAUTH"
    ranked_by_id = {h["hospital_id"]: h for h in res["ranked_hospitals"]}
    assert "HOSP9G13786" in ranked_by_id
    assert ranked_by_id["HOSP9G13786"]["distance_km"] < 0.5
    assert ranked_by_id["HOSP9G13786"]["eta_minutes"] == 2
    assert "&origin=25.2745,82.9996" in res["preauth_handover"]["google_maps_url"]

    # WebSocket location_update + voice confirmation preserves live GPS
    client = TestClient(app)
    with client.websocket_connect("/ws/voice-triage/sess_ws_gps") as ws:
        ws.receive_json()  # session_ready
        ws.send_json({"type": "location_update", "coordinates": bhu_gps})
        loc_ack = ws.receive_json()
        assert loc_ack["type"] == "location_ack"
        assert loc_ack["coordinates"] == bhu_gps

        ws.send_json(
            {
                "type": "text_utterance",
                "text": "Chhati mein teekha dard ho raha hai",
                "current_shift": "night_20_08",
            }
        )
        triage_msg = _recv_ws_triage(ws)
        assert triage_msg["result"]["current_state"] == "SPOKEN_CONFIRMATION"
        ws_ids = {h["hospital_id"] for h in triage_msg["result"]["ranked_hospitals"]}
        assert "HOSP9G13786" in ws_ids

        ws.send_json({"type": "text_utterance", "text": "Yes, call karo"})
        confirmed = _recv_ws_triage(ws)
        assert confirmed["result"]["current_state"] == "HANDOVER_PREAUTH"
        assert "&origin=25.2745,82.9996" in confirmed["result"]["preauth_handover"]["google_maps_url"]


@pytest.mark.asyncio
async def test_phase4_devanagari_triage_clarification_and_twoway_twilio_dialogue() -> None:
    fs = FirestoreService(use_local=True)
    orch = AyushSyncOrchestrator(firestore_service=fs, desk_timeout_seconds=0.05)

    # 1. Greeting without symptom asks for clarification instead of defaulting to DDU Hospital
    greet = await orch.run_triage(session_id="sess_greet", transcript="Hello namaste")
    assert greet["current_state"] == "CLARIFY_SYMPTOMS"
    assert greet["ranked_hospitals"] == []

    # 2. Devanagari Hindi speech ("मेरे पापा को सीने में दर्द हो रहा है") routes to Cardiology (MC), NOT ER/DDU
    devanagari = await orch.run_triage(
        session_id="sess_hi_01",
        transcript="मेरे पापा को सीने में दर्द और घबराहट हो रही है",
        origin_landmark="Varanasi_Cantt_Station",
        current_shift="night_20_08",
    )
    assert devanagari["current_state"] == "SPOKEN_CONFIRMATION"
    assert devanagari["triage_assessment"]["specialty_code"] == "MC"
    assert devanagari["ranked_hospitals"][0]["hospital_id"] != "HOSP_UP_VNS_001"
    assert devanagari["ranked_hospitals"][0]["is_open_24x7"] is True
    assert devanagari["ranked_hospitals"][0]["pmjay_empanelled"] is True

    # 3. Two-way conversational Twilio turn logic: Ayushman rejected -> fails over; Ayushman + doctor + bed -> confirms
    ranked = await orch.agent2.find_top_hospitals("MC", "Varanasi_Cantt_Station", True, "night_20_08")
    from src.adk_agents.agent3_outbound_desk import TwilioCallSession

    desk = Agent3OutboundDesk(firestore_service=fs, public_base_url="https://example.run.app")
    s1 = TwilioCallSession(
        call_id="c_rej",
        hospital=ranked[0],
        chief_complaint="Cardiology chest pain",
        required_bed_type="icu_ventilator",
        origin_landmark="Varanasi_Cantt_Station",
        public_base_url="https://example.run.app",
    )
    desk.active_twilio_calls["c_rej"] = s1
    open_xml = desk.build_opening_twiml(s1)
    assert "Ayushman Bharat" in open_xml
    rej_xml = desk.process_twilio_desk_turn("c_rej", speech_result="Nahi, Ayushman card abhi nahi chalta")
    assert "<Hangup/>" in rej_xml
    assert s1.final_outcome == "REJECTED_PMJAY_NOT_ACCEPTED"

    s2 = TwilioCallSession(
        call_id="c_ok",
        hospital=ranked[1],
        chief_complaint="Cardiology chest pain",
        required_bed_type="icu_ventilator",
        origin_landmark="Varanasi_Cantt_Station",
        public_base_url="https://example.run.app",
    )
    desk.active_twilio_calls["c_ok"] = s2
    desk.build_opening_twiml(s2)
    step1_xml = desk.process_twilio_desk_turn("c_ok", speech_result="Haan Ayushman card accept hota hai")
    assert "cardiologist" in step1_xml.lower() and "bed" in step1_xml.lower()
    assert s2.final_outcome is None
    step2_xml = desk.process_twilio_desk_turn("c_ok", speech_result="Haan emergency open hai, doctor aur ICU bed available hai")
    assert "<Hangup/>" in step2_xml
    assert s2.final_outcome == "CONFIRMED_AVAILABLE"
    assert len(s2.dialogue_transcript) >= 4


@pytest.mark.asyncio
async def test_phase4_conversational_brain_db_web_search_and_out_of_scope() -> None:
    from src.services.conversational_brain import ConversationalBrain
    from src.services.web_search_service import WebSearchService

    fs = FirestoreService(use_local=True)
    orch = AyushSyncOrchestrator(firestore_service=fs, desk_timeout_seconds=0.05)

    def _mock_web(request: httpx.Request) -> httpx.Response:
        if "api.duckduckgo.com" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "Heading": "Ayushman Bharat PM-JAY",
                    "AbstractText": "Ayushman Bharat PM-JAY provides INR 5 lakh health cover per family per year and toll-free helpline 14555.",
                    "AbstractURL": "https://pmjay.gov.in/",
                },
            )
        return httpx.Response(404)

    brain = ConversationalBrain(
        orchestrator=orch,
        web_search=WebSearchService(http_transport=httpx.MockTransport(_mock_web)),
    )
    brain._gemini_disabled = True  # Test deterministic reasoning + web fallback directly

    # 1. Non-repeating greetings
    g1 = await brain.handle_turn("s_b", "Hello", history=[])
    g2 = await brain.handle_turn("s_b", "Hello", history=[{"role": "user", "text": "hello"}])
    assert g1["current_state"] == "CONVERSATIONAL_REPLY"
    assert g1["final_voice_response_hindi"] != g2["final_voice_response_hindi"]

    # 2. Out-of-scope refusal
    oos = await brain.handle_turn("s_b", "Who won yesterday's IPL cricket match?", history=[])
    assert oos["current_state"] == "OUT_OF_SCOPE"
    assert "can't provide" in oos["final_voice_response_hindi"].lower()

    # 3. Grounded Firestore DB lookup (specific hospital beds & phone)
    db_q = await brain.handle_turn("s_b", "How many ICU beds does Heritage Hospital have?", history=[])
    assert db_q["current_state"] == "KNOWLEDGE_ANSWER"
    assert "Heritage Hospitals" in db_q["final_voice_response_hindi"]

    # 4. Live Internet Search fallback for PM-JAY question not in DB
    web_q = await brain.handle_turn("s_b", "What is the Ayushman Bharat PM-JAY helpline number?", history=[])
    assert web_q["current_state"] == "WEB_SEARCH_ANSWER"
    assert "14555" in web_q["final_voice_response_hindi"]
    assert web_q["knowledge_sources"][0]["url"] == "https://pmjay.gov.in/"


@pytest.mark.asyncio
async def test_phase4_nearby_open_hospitals_gps_night_and_osm_fallback() -> None:
    from datetime import datetime
    from src.adk_agents.agent2_roster_matcher import IST_TZ
    from src.services.conversational_brain import ConversationalBrain
    from src.services.nearby_hospital_service import NearbyHospitalService

    fs = FirestoreService(use_local=True)
    orch = AyushSyncOrchestrator(firestore_service=fs, desk_timeout_seconds=0.05)

    def _mock_overpass(request: httpx.Request) -> httpx.Response:
        if "overpass" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "elements": [
                        {
                            "type": "node",
                            "id": 101,
                            "lat": 28.6145,
                            "lon": 77.2100,
                            "tags": {
                                "name": "Day Clinic Closed At Night",
                                "amenity": "clinic",
                                "opening_hours": "Mo-Su 09:00-18:00",
                            },
                        },
                        {
                            "type": "node",
                            "id": 102,
                            "lat": 28.6150,
                            "lon": 77.2120,
                            "tags": {
                                "name": "Delhi 24x7 Trauma Hospital",
                                "amenity": "hospital",
                                "opening_hours": "24/7",
                                "phone": "+91-11-26588500",
                            },
                        },
                    ]
                },
            )
        return httpx.Response(404)

    nearby_svc = NearbyHospitalService(
        firestore_service=fs,
        http_transport=httpx.MockTransport(_mock_overpass),
    )
    brain = ConversationalBrain(orchestrator=orch, nearby_hospitals=nearby_svc)
    brain._gemini_disabled = True

    # 1. Asking "can you check near open hospital to me" from BHU GPS must NOT return wrong hospital or Cantt
    bhu_gps = {"latitude": 25.2746, "longitude": 82.9994}
    r_bhu = await brain.handle_turn(
        "s_near_1",
        "can you check near open hospital to me",
        history=[],
        origin_landmark="Varanasi_Cantt_Station",
        current_shift="night_20_08",
        caller_coordinates=bhu_gps,
    )
    assert r_bhu["current_state"] == "KNOWLEDGE_ANSWER"
    assert r_bhu["knowledge_facts"]["used_live_gps"] is True
    assert r_bhu["ranked_hospitals"][0]["hospital_name"] == "Sir Sunderlal Hospital (IMS, BHU)"
    assert r_bhu["ranked_hospitals"][0]["distance_km"] < 0.5
    # Non-24x7 UCHC Durgakund (nearby Durgakund/Lanka) must be excluded on night shift
    assert all(h["hospital_id"] != "HOSP_UP_VNS_008" for h in r_bhu["ranked_hospitals"])

    # 1b. Same query from Cantt GPS must return Cantt-side hospitals, NOT BHU!
    cantt_gps = {"latitude": 25.3270, "longitude": 82.9870}
    r_cantt = await brain.handle_turn(
        "s_near_1b",
        "can you check near open hospital to me",
        history=[],
        origin_landmark="Lanka_BHU",
        current_shift="night_20_08",
        caller_coordinates=cantt_gps,
    )
    assert r_cantt["current_state"] == "KNOWLEDGE_ANSWER"
    assert r_cantt["ranked_hospitals"][0]["hospital_name"] != "Sir Sunderlal Hospital (IMS, BHU)"
    assert r_cantt["ranked_hospitals"][0]["distance_km"] < 3.5

    # 2. Saying "nearest" with emergency symptoms preserves Live GPS (unless explicit text landmark given)
    r_triage_gps = await orch.run_triage(
        session_id="s_near_2",
        transcript="Mere papa ko chest pain hai, find nearest open hospital around me",
        origin_landmark="Varanasi_Cantt_Station",
        current_shift="night_20_08",
        caller_coordinates=bhu_gps,
    )
    assert r_triage_gps["current_state"] == "SPOKEN_CONFIRMATION"
    assert r_triage_gps["ranked_hospitals"][0]["hospital_name"] in {
        "Sir Sunderlal Hospital (IMS, BHU)",
        "Heritage Hospitals",
    }
    assert r_triage_gps["ranked_hospitals"][0]["distance_km"] < 1.5

    # 3. Outside Varanasi GPS uses Overpass live lookup and filters closed clinics vs 24/7 hospitals
    night_dt = datetime(2026, 12, 5, 23, 30, tzinfo=IST_TZ)
    delhi_res = await nearby_svc.find_nearby_open_hospitals(
        caller_coordinates={"latitude": 28.6139, "longitude": 77.2090},
        now=night_dt,
        top_k=3,
    )
    assert delhi_res["mode"] == "osm_live"
    assert len(delhi_res["hospitals"]) == 1
    assert delhi_res["hospitals"][0]["hospital_name"] == "Delhi 24x7 Trauma Hospital"
    assert delhi_res["hospitals"][0]["open_status_label"] == "Open 24x7"


def test_phase4_full_e2e_caller_discovery_then_twilio_call_and_bed_booking() -> None:
    """Verify full lifecycle: Greeting -> Issue Clarification -> Open/Doctor Match -> Confirm -> 2-Way Call -> Book Bed."""
    client = TestClient(app)

    # Multi-turn WebSocket session: agent talks to caller first, discovers symptoms, then confirms & books
    with client.websocket_connect("/ws/voice-triage/sess_full_flow") as ws:
        ready = ws.receive_json()
        assert ready["type"] == "session_ready"

        # Turn 1: Greeting -> Conversational welcome
        ws.send_json({"type": "text_utterance", "text": "Hello"})
        m1 = _recv_ws_triage(ws)["result"]
        assert m1["current_state"] == "CONVERSATIONAL_REPLY"

        # Turn 2: Vague help request -> Agent asks what symptom/issue the patient has (NO premature hospital call!)
        ws.send_json({"type": "text_utterance", "text": "Mere papa bimaar hain, madad chahiye"})
        m2 = _recv_ws_triage(ws)["result"]
        assert m2["current_state"] == "CLARIFY_SYMPTOMS"
        assert m2["ranked_hospitals"] == []

        # Turn 3: User describes real issue -> Agent finds nearest open hospital + on-duty Cardiologist & asks consent
        ws.send_json(
            {
                "type": "text_utterance",
                "text": "Unhe achanak sine mein teekha dard aur pasina aa raha hai",
                "origin_landmark": "Varanasi_Cantt_Station",
                "current_shift": "night_20_08",
                "caller_coordinates": {"latitude": 25.2746, "longitude": 82.9994},
            }
        )
        m3 = _recv_ws_triage(ws)["result"]
        assert m3["current_state"] == "SPOKEN_CONFIRMATION"
        assert m3["triage_assessment"]["specialty_code"] == "MC"
        assert len(m3["ranked_hospitals"]) >= 1
        assert m3["ranked_hospitals"][0]["is_open_24x7"] is True

        # Turn 4: Verbal confirmation ("Haan, call karo") calls hospital (simulated 2-way dialogue) & books ICU bed
        ws.send_json(
            {
                "type": "text_utterance",
                "text": "Haan, call karo",
                "simulated_desk_outcomes": {m3["ranked_hospitals"][0]["hospital_id"]: "CONFIRMED_AVAILABLE"},
            }
        )
        m4_msg = _recv_ws_triage(ws)
        m4 = m4_msg["result"]
        assert m4["current_state"] == "HANDOVER_PREAUTH"
        assert m4["preauth_handover"]["preauth_token"].startswith("PMJ-VNS-")
        attempts = m4["desk_verification"]["attempts"]
        assert len(attempts) == 1
        assert attempts[0]["parsed_outcome"] == "CONFIRMED_AVAILABLE"
        assert len(attempts[0]["dialogue_transcript"]) >= 4

    # Verify REST endpoint also handles vague clarification -> symptom triage -> verbal confirmation -> bed booking
    r1 = client.post("/api/v1/triage/turn", json={"session_id": "rest_full_1", "transcript": "I need help"}).json()
    assert r1["current_state"] == "CLARIFY_SYMPTOMS"

    r2 = client.post(
        "/api/v1/triage/turn",
        json={
            "session_id": "rest_full_1",
            "transcript": "Mere papa ko sine mein dard hai aur ghabrahat ho rahi hai",
            "current_shift": "night_20_08",
        },
    ).json()
    assert r2["current_state"] == "SPOKEN_CONFIRMATION"
    top_hid = r2["ranked_hospitals"][0]["hospital_id"]

    r3 = client.post(
        "/api/v1/triage/turn",
        json={
            "session_id": "rest_full_1",
            "transcript": "Yes, book it",
            "simulated_desk_outcomes": {top_hid: "CONFIRMED_AVAILABLE"},
        },
    ).json()
    assert r3["current_state"] == "HANDOVER_PREAUTH"
    assert r3["preauth_handover"]["preauth_token"].startswith("PMJ-VNS-")


def test_phase4_twilio_devanagari_english_asr_variants() -> None:
    """Ensure hi-IN ASR Devanagari outputs like 'यस!' and 'हां मिल जाएगा।' confirm cleanly."""
    from src.adk_agents.agent3_outbound_desk import TwilioCallSession

    fs = FirestoreService(use_local=True)
    desk = Agent3OutboundDesk(firestore_service=fs)
    orch = AyushSyncOrchestrator(firestore_service=fs)
    ranked = orch.agent2.find_top_hospitals(
        specialty_code="MC", origin_landmark="Varanasi_Cantt_Station", current_shift="night_20_08"
    )
    import asyncio

    top_hosps = asyncio.run(ranked)
    s = TwilioCallSession(
        call_id="asr_dev",
        hospital=top_hosps[0],
        chief_complaint="Cardiology (critical): sine mein dard",
        required_bed_type="icu_ventilator",
        origin_landmark="Varanasi_Cantt_Station",
        public_base_url="https://example.ngrok-free.dev",
    )
    desk.active_twilio_calls["asr_dev"] = s
    open_twiml = desk.build_opening_twiml(s)
    assert "Cardiology (critical):" not in open_twiml
    assert "sine mein dard" in open_twiml

    # Turn 1: Twilio hi-IN ASR returns "यस!" -> dynamically switches to en-IN!
    xml1 = desk.process_twilio_desk_turn("asr_dev", speech_result="यस!")
    assert "on duty" in xml1.lower()
    assert 'language="en-IN"' in xml1
    assert s.ayushman_accepted is True

    # Turn 2: Twilio ASR returns "हां मिल जाएगा।"
    xml2 = desk.process_twilio_desk_turn("asr_dev", speech_result="हां मिल जाएगा।")
    assert "<Hangup/>" in xml2
    assert s.final_outcome == "CONFIRMED_AVAILABLE"


def test_phase4_english_bilingual_ws_ping_and_latest_endpoint() -> None:
    """Verify full English conversation, non-blocking WS ping during call, /latest sync, and 'हाउ कैन आई?' Twilio handling."""
    from src.adk_agents.agent3_outbound_desk import TwilioCallSession

    client = TestClient(app)

    with client.websocket_connect("/ws/voice-triage/sess_en_live") as ws:
        ready = ws.receive_json()
        assert ready["type"] == "session_ready"

        # Ping keepalive works cleanly
        ws.send_json({"type": "ping"})
        pong_msg = ws.receive_json()
        while pong_msg.get("type") in {"audio_egress", "latency_telemetry"}:
            pong_msg = ws.receive_json()
        assert pong_msg["type"] == "pong"

        # 1. English greeting & clarification
        ws.send_json({"type": "text_utterance", "text": "I need help"})
        clarify = _recv_ws_triage(ws)["result"]
        assert clarify["current_state"] == "CLARIFY_SYMPTOMS"
        assert clarify["response_language"] == "en"
        assert "Please tell me what symptoms" in clarify["final_voice_response_hindi"]

        # 2. English emergency symptoms -> English readback confirmation
        ws.send_json(
            {
                "type": "text_utterance",
                "text": "My father has severe chest pain and sweating",
                "current_shift": "night_20_08",
            }
        )
        sp_conf = _recv_ws_triage(ws)["result"]
        assert sp_conf["current_state"] == "SPOKEN_CONFIRMATION"
        assert sp_conf["response_language"] == "en"
        assert "Should I call the hospital desk" in sp_conf["final_voice_response_hindi"]
        top_hid = sp_conf["ranked_hospitals"][0]["hospital_id"]

        # 3. English verbal confirmation triggers non-blocking call_status + HANDOVER_PREAUTH
        ws.send_json(
            {
                "type": "text_utterance",
                "text": "Yes, book it",
                "simulated_desk_outcomes": {top_hid: "CONFIRMED_AVAILABLE"},
            }
        )
        msg_a = ws.receive_json()
        while msg_a.get("type") in {"heartbeat", "audio_egress", "latency_telemetry"}:
            msg_a = ws.receive_json()
        if msg_a["type"] == "call_status":
            assert msg_a["status"] == "in_progress"
            msg_b = _recv_ws_triage(ws)
        else:
            msg_b = msg_a
        assert msg_b["type"] == "triage_response"
        res = msg_b["result"]
        assert res["current_state"] == "HANDOVER_PREAUTH"
        assert res["response_language"] == "en"
        assert "confirmed and booked" in res["final_voice_response_hindi"].lower()

    # /latest returns completed result even after WebSocket closes
    latest = client.get("/api/v1/sessions/sess_en_live/latest")
    assert latest.status_code == 200
    body = latest.json()
    assert body["in_progress"] is False
    assert body["result"]["current_state"] == "HANDOVER_PREAUTH"

    # Twilio handles "हाउ कैन आई?" (How can I help?) by explaining patient issue in en-IN
    fs = FirestoreService(use_local=True)
    desk = Agent3OutboundDesk(firestore_service=fs)
    orch = AyushSyncOrchestrator(firestore_service=fs)
    import asyncio

    ranked = asyncio.run(
        orch.agent2.find_top_hospitals(
            specialty_code="MC", origin_landmark="Varanasi_Cantt_Station", current_shift="night_20_08"
        )
    )
    sess = TwilioCallSession(
        call_id="en_q",
        hospital=ranked[0],
        chief_complaint="Cardiology (critical): severe chest pain",
        required_bed_type="icu_ventilator",
        origin_landmark="Varanasi_Cantt_Station",
        public_base_url="https://example.ngrok-free.dev",
        preferred_language="hinglish",
    )
    desk.active_twilio_calls["en_q"] = sess
    desk.build_opening_twiml(sess)
    q_xml = desk.process_twilio_desk_turn("en_q", speech_result="हाउ कैन आई?")
    assert 'language="en-IN"' in q_xml
    assert "severe chest pain" in q_xml
    assert sess.preferred_language == "en"


def test_phase4_mobile_ui_pwa_routes_and_gcp_cloud_run_readiness(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify favicon/manifest routes, dedicated mobile UI markup, Cloud Run webhook detection, and Vertex Live flag."""
    from main import orchestrator as app_orch
    from src.live_orchestrator.gemini_live_client import GeminiLiveClient

    client = TestClient(app)

    fav = client.get("/favicon.ico")
    assert fav.status_code == 200
    assert "<svg" in fav.text

    man = client.get("/manifest.webmanifest")
    assert man.status_code == 200
    assert man.json()["display"] == "standalone"

    html = client.get("/").text
    assert "viewport-fit=cover" in html
    assert "mobileBottomDock" not in html  # uses class mobile-bottom-dock
    assert "mobile-bottom-dock" in html
    assert "mobileTabs" in html
    assert "@container" in html
    assert "triggerInitialVoiceGreeting" in html
    assert "hasGreetedCaller" in html

    # Cloud Run proxy headers dynamically configure Twilio webhook base URL when unset
    prev_url = app_orch.agent3.public_base_url
    try:
        app_orch.agent3.public_base_url = ""
        r_proxy = client.get(
            "/",
            headers={"x-forwarded-host": "ayushsync-core-demo.a.run.app", "x-forwarded-proto": "https"},
        )
        assert r_proxy.status_code == 200
        assert app_orch.agent3.public_base_url == "https://ayushsync-core-demo.a.run.app"
        health = client.get("/health").json()
        assert health["public_webhook_ready"] is True
    finally:
        app_orch.agent3.public_base_url = prev_url

    # GeminiLiveClient supports Vertex AI IAM on GCP Cloud Run
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    monkeypatch.setenv("GCP_PROJECT", "test-gcp-proj")
    monkeypatch.setenv("GCP_REGION", "asia-south1")
    monkeypatch.delenv("GEMINI_LIVE_MODEL", raising=False)
    monkeypatch.delenv("VERTEX_LIVE_LOCATION", raising=False)
    vc = GeminiLiveClient(api_key="")
    assert vc.use_vertex is True
    assert vc.model == "gemini-live-2.5-flash-native-audio"
    assert vc.gcp_region == "us-central1"
    assert vc.is_live_api_configured is True

    health_v = client.get("/health").json()
    assert health_v["vertex_ai_enabled"] is True
    assert health_v["vertex_live_location"] == "us-central1"
    assert health_v["vertex_text_location"] == "global"
    assert health_v["gemini_live_model"] == "gemini-live-2.5-flash-native-audio"

    # First-tap conversational greeting describes AyushSync's emergency, bed-booking, 108 & PM-JAY help
    r_hello = client.post("/api/v1/triage/turn", json={"session_id": "greet_en_1", "transcript": "Hello"})
    assert r_hello.status_code == 200
    g_en = r_hello.json()
    assert g_en["current_state"] == "CONVERSATIONAL_REPLY"
    assert "AyushSync" in g_en["final_voice_response_hindi"]
    assert "hospital" in g_en["final_voice_response_hindi"].lower()
    assert "108" in g_en["final_voice_response_hindi"] or "bed" in g_en["final_voice_response_hindi"].lower()

    r_namaste = client.post("/api/v1/triage/turn", json={"session_id": "greet_hi_1", "transcript": "Namaste"})
    assert r_namaste.status_code == 200
    g_hi = r_namaste.json()
    assert g_hi["current_state"] == "CONVERSATIONAL_REPLY"
    assert "AyushSync" in g_hi["final_voice_response_hindi"]
    assert "hospital" in g_hi["final_voice_response_hindi"].lower()


@pytest.mark.asyncio
async def test_phase4_vertex_llm_reasoning_on_caller_and_twilio_phone_turns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify end-to-end Vertex Gemini reasoning helper shapes both caller & Twilio phone turns."""
    import src.adk_agents.agent3_outbound_desk as a3_mod
    import src.services.conversational_brain as cb_mod
    from src.adk_agents.agent3_outbound_desk import TwilioCallSession

    fs = FirestoreService(use_local=True)
    orch = AyushSyncOrchestrator(firestore_service=fs)
    brain = cb_mod.ConversationalBrain(orchestrator=orch)

    async def _mock_brain_vertex(**kwargs):
        if "CONVERSATIONAL_GREETING" in kwargs.get("system_instruction", ""):
            return {"reply": "Hello from Vertex Gemini! How can I assist with your emergency today?"}
        return None

    monkeypatch.setattr(cb_mod, "generate_vertex_json", _mock_brain_vertex)
    g_res = await brain.handle_turn("s_vtx", "Hello", history=[])
    assert g_res["final_voice_response_hindi"] == "Hello from Vertex Gemini! How can I assist with your emergency today?"

    # Nuanced hospital reply on live Twilio webhook turn reasoned by Vertex Gemini
    ranked = await orch.agent2.find_top_hospitals(
        specialty_code="MC", origin_landmark="Varanasi_Cantt_Station", current_shift="night_20_08"
    )
    sess = TwilioCallSession(
        call_id="vtx_call",
        hospital=ranked[0],
        chief_complaint="chest pain",
        required_bed_type="icu_ventilator",
        origin_landmark="Varanasi_Cantt_Station",
        public_base_url="https://ayushsync.example.run.app",
        preferred_language="en",
    )
    orch.agent3.active_twilio_calls["vtx_call"] = sess

    async def _mock_twilio_vertex(**kwargs):
        return {
            "ayushman": True,
            "ward_open": True,
            "doctor": True,
            "bed": True,
            "outcome": "CONFIRMED_AVAILABLE",
            "language": "en",
            "reply_speech": "Wonderful, thank you! Please reserve ICU bed 2 with Dr. Sharma now.",
        }

    monkeypatch.setattr(a3_mod, "generate_vertex_json", _mock_twilio_vertex)
    twiml = await orch.agent3.aprocess_twilio_desk_turn(
        "vtx_call",
        speech_result="Yes Ayushman works, Dr. Sharma is in emergency, ICU bed 2 is ready.",
    )
    assert "<Hangup/>" in twiml
    assert 'language="en-IN"' in twiml
    assert "ICU bed 2" in twiml
    assert sess.final_outcome == "CONFIRMED_AVAILABLE"


def test_phase4_mandatory_location_10km_ayushman_and_non_ayushman_whatsapp_booking() -> None:
    """Verify mandatory location, <10 km PM-JAY + closer Non-Ayushman discovery, choice, call, & WhatsApp."""
    client = TestClient(app)

    # 1. Location is mandatory when unset & location_required=True
    r1 = client.post(
        "/api/v1/triage/turn",
        json={
            "session_id": "sess_loc_10km",
            "transcript": "My father has severe chest pain and sweating",
            "origin_landmark": "",
            "location_required": True,
            "current_shift": "night_20_08",
            "caller_phone": "+919988776655",
        },
    )
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["current_state"] == "REQUIRE_LOCATION"
    assert "location" in d1["final_voice_response_hindi"].lower()

    # 2. User provides area -> resumes cardiac triage & returns ALL <=10 km PM-JAY + closer Non-PM-JAY options
    r2 = client.post(
        "/api/v1/triage/turn",
        json={
            "session_id": "sess_loc_10km",
            "transcript": "I am near Godowlia Chowk",
            "origin_landmark": "",
            "location_required": True,
            "current_shift": "night_20_08",
            "caller_phone": "+919988776655",
        },
    )
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["current_state"] == "SPOKEN_CONFIRMATION"
    opts = d2["hospital_options_under_10km"]
    pmjay_list = opts["ayushman_hospitals"]
    non_pm_closer = opts["non_ayushman_closer_hospitals"]
    assert len(pmjay_list) >= 3
    assert all(h["distance_km"] <= 10.0 and h["pmjay_empanelled"] is True for h in pmjay_list)
    assert len(non_pm_closer) >= 1
    nearest_pm_km = pmjay_list[0]["distance_km"]
    assert all(h["distance_km"] < nearest_pm_km and h["pmjay_empanelled"] is False for h in non_pm_closer)
    assert "km" in d2["final_voice_response_hindi"].lower()
    assert "ayushman" in d2["final_voice_response_hindi"].lower()

    # 3. User picks the closer Non-Ayushman hospital by name -> Agent 3 calls, verifies doctor & bed, & sends WhatsApp
    chosen_non = non_pm_closer[0]
    r3 = client.post(
        "/api/v1/triage/turn",
        json={
            "session_id": "sess_loc_10km",
            "transcript": f"Call and book {chosen_non['hospital_name']}",
            "caller_phone": "+919988776655",
        },
    )
    assert r3.status_code == 200
    d3 = r3.json()
    assert d3["current_state"] == "HANDOVER_PREAUTH"
    handover = d3["preauth_handover"]
    assert handover["hospital_id"] == chosen_non["hospital_id"]
    assert handover["pmjay_empanelled"] is False
    assert handover["preauth_token"].startswith("EMG-VNS-")
    assert handover["bed_reserved"] is True
    assert handover["hospital_phone"] == chosen_non["casualty_desk_phone"]
    assert "https://wa.me/919988776655?text=" in handover["whatsapp_share_url"]
    assert "google.com/maps/dir/" in handover["whatsapp_message_text"]
    assert chosen_non["casualty_desk_phone"] in handover["whatsapp_message_text"]

    # 4. Separate WebSocket flow selecting a PM-JAY hospital within 10 km
    with client.websocket_connect("/ws/voice-triage/sess_ws_select_pmjay") as ws:
        ws.receive_json()  # session_ready
        ws.send_json(
            {
                "type": "text_utterance",
                "text": "Mere papa ko sine mein dard ho raha hai",
                "origin_landmark": "Lanka_BHU",
                "location_required": True,
                "current_shift": "night_20_08",
                "caller_phone": "+919876543210",
            }
        )
        msg1 = ws.receive_json()
        while msg1.get("type") in {"call_status", "heartbeat", "audio_egress", "latency_telemetry"}:
            msg1 = ws.receive_json()
        sp = msg1["result"]
        assert sp["current_state"] == "SPOKEN_CONFIRMATION"
        ayush_opts = sp["hospital_options_under_10km"]["ayushman_hospitals"]
        assert len(ayush_opts) >= 2
        target_pm = ayush_opts[-1]

        ws.send_json(
            {
                "type": "text_utterance",
                "text": f"Select and book {target_pm['hospital_name']}",
                "selected_hospital_id": target_pm["hospital_id"],
                "user_confirmed_outbound": True,
                "caller_phone": "+919876543210",
            }
        )
        msg2 = ws.receive_json()
        while msg2.get("type") in {"call_status", "heartbeat", "audio_egress", "latency_telemetry"}:
            msg2 = ws.receive_json()
        booked = msg2["result"]
        assert booked["current_state"] == "HANDOVER_PREAUTH"
        assert booked["preauth_handover"]["hospital_id"] == target_pm["hospital_id"]
        assert booked["preauth_handover"]["preauth_token"].startswith("PMJ-VNS-")
        assert "https://wa.me/919876543210?text=" in booked["preauth_handover"]["whatsapp_share_url"]

"""End-to-end verification tests across Phases 1-6 of AyushSync."""

from __future__ import annotations

import time
import numpy as np
import pytest
from fastapi.testclient import TestClient

from main import app
from scripts.run_benchmark_eval import synthesize_noise_profile, synthesize_speech_burst
from scripts.seed_firestore import build_collections
from src.adk_agents.state_machine import AyushSyncOrchestrator
from src.audio_edge.noise_filter import AudioNoiseFilter
from src.audio_edge.vad_bargein import VADBargeInDetector
from src.services.firestore_service import FirestoreService, mask_abha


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


def test_phase3_fastapi_health_and_websocket_barge_in() -> None:
    client = TestClient(app)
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
                "type": "control",
                "action": "barge_in",
                "is_interruption": True,
                "timestamp_ms": int(time.time() * 1000) - 20,
            }
        )
        ack = ws.receive_json()
        assert ack["event"] == "playback_flushed"
        assert ack["cutoff_ms"] < 250.0

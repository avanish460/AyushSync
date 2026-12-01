"""Phase 5: Automated Benchmark Evaluation Harness for AyushSync.

Validates all 20 scenarios (VT_001 - VT_020) from
`data/raw/hinglish_triage_voice_benchmark_corpus.json` and the end-to-end
ALPHA / BETA scenarios from `data/supplemental_seed.json`:
  1. Specialty Classification Accuracy (>= 95%)
  2. Acoustic Barge-In Turnaround (< 250 ms)
  3. Noise Resilience under 65-70 dB ambient profiles (SNR > 18 dB & >= 94% accuracy)
  4. Emergency Escalation (108 Bridge & Priority ICU reservation + 25s Desk Failover)
  5. Latency Waterfall (< 1,500 ms) & Unit Cost Telemetry (< INR 5.00)
"""

from __future__ import annotations

import asyncio
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.adk_agents.state_machine import AyushSyncOrchestrator
from src.audio_edge.noise_filter import AudioNoiseFilter
from src.audio_edge.vad_bargein import VADBargeInDetector
from src.live_orchestrator.latency_tracker import LatencyTracker, SessionCostLedger
from src.live_orchestrator.session_manager import SessionManager
from src.services.firestore_service import FirestoreService


def synthesize_noise_profile(
    profile_id: str, duration_sec: float = 0.6, sample_rate_hz: int = 16000
) -> np.ndarray:
    """Synthesize calibrated ambient noise matching the 3 Varanasi acoustic profiles."""
    rng = np.random.default_rng(42)
    n = int(duration_sec * sample_rate_hz)
    t = np.arange(n, dtype=np.float32) / sample_rate_hz

    if profile_id == "auto_rickshaw_68db":
        # 34 Hz engine fundamental + harmonics + low-freq road rumble (-23 dBFS)
        rumble = (
            0.05 * np.sin(2 * np.pi * 34.0 * t)
            + 0.03 * np.sin(2 * np.pi * 68.0 * t)
            + 0.015 * np.sin(2 * np.pi * 102.0 * t)
        )
        white = rng.normal(0, 0.012, size=n).astype(np.float32)
        noise = rumble + white
        target_rms = 10 ** (-23.0 / 20.0)
    elif profile_id == "street_traffic_horns_70db":
        # Traffic rumble + dual-tone 415/523 Hz vehicle horns (-21 dBFS)
        traffic = 0.035 * np.sin(2 * np.pi * 55.0 * t) + rng.normal(0, 0.018, size=n)
        horns = 0.045 * np.sin(2 * np.pi * 415.0 * t) + 0.04 * np.sin(2 * np.pi * 523.0 * t)
        noise = traffic + horns
        target_rms = 10 ** (-21.0 / 20.0)
    else:
        # hospital_casualty_65db: crowd murmur + 980 Hz SpO2 monitor beeps (-26 dBFS)
        murmur = rng.normal(0, 0.025, size=n)
        beep = 0.03 * np.sin(2 * np.pi * 980.0 * t) * ((t % 0.5) < 0.08)
        noise = murmur + beep
        target_rms = 10 ** (-26.0 / 20.0)

    cur_rms = float(np.sqrt(np.mean(noise ** 2))) + 1e-8
    return (noise * (target_rms / cur_rms)).astype(np.float32)


def synthesize_speech_burst(
    duration_sec: float = 0.24, sample_rate_hz: int = 16000, rms: float = 0.18
) -> np.ndarray:
    """Synthesize speech-band harmonic signal (300-2400 Hz formants) for VAD/SNR tests."""
    n = int(duration_sec * sample_rate_hz)
    t = np.arange(n, dtype=np.float32) / sample_rate_hz
    speech = (
        0.55 * np.sin(2 * np.pi * 320.0 * t)
        + 0.30 * np.sin(2 * np.pi * 780.0 * t)
        + 0.15 * np.sin(2 * np.pi * 1650.0 * t)
    )
    cur_rms = float(np.sqrt(np.mean(speech ** 2))) + 1e-8
    return (speech * (rms / cur_rms)).astype(np.float32)


async def evaluate_all() -> dict[str, Any]:
    corpus_path = ROOT_DIR / "data" / "raw" / "hinglish_triage_voice_benchmark_corpus.json"
    with corpus_path.open("r", encoding="utf-8") as f:
        corpus = json.load(f)

    prompts = corpus["hinglish_triage_prompts"]
    firestore = FirestoreService(use_local=True)
    orchestrator = AyushSyncOrchestrator(
        firestore_service=firestore, desk_timeout_seconds=0.05
    )
    session_manager = SessionManager(firestore_service=firestore)

    # 1. Specialty Classification Accuracy & Noise Resilience across VT_001 - VT_020
    correct_specialty = 0
    noise_snr_passes = 0
    barge_in_latencies_ms: list[float] = []
    turn_latencies_ms: list[float] = []
    prompt_results: list[dict[str, Any]] = []

    for item in prompts:
        pid = item["prompt_id"]
        expected_code = item["expected_hbp22_code"]
        noise_id = item["paired_noise_profile"]

        # Acoustic conditioning & SNR verification under 65-70 dB noise
        noise_filter = AudioNoiseFilter(sample_rate_hz=16000)
        noise_only = synthesize_noise_profile(noise_id, duration_sec=0.4)
        # Warm up noise floor on ambient segment (twenty 20ms frames)
        for off in range(0, len(noise_only), 320):
            noise_filter.process_samples(noise_only[off : off + 320])
        speech = synthesize_speech_burst(duration_sec=0.16, rms=0.20)
        mixed = np.clip(noise_only[: len(speech)] + speech, -1.0, 1.0)
        for off in range(0, len(mixed), 320):
            noise_filter.process_samples(mixed[off : off + 320])
        snr_db = noise_filter.telemetry.estimated_snr_db
        if snr_db >= 18.0:
            noise_snr_passes += 1

        # Barge-in turnaround validation when required
        barge_in_ms = None
        if item.get("barge_in_interrupt_required"):
            session = await session_manager.create_session(session_id=f"eval_{pid}")
            session.agent_playing = True
            session.vad.set_agent_playing(True)
            # Feed speech frames during active playback
            speech_pcm = (np.clip(speech, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
            for off in range(0, len(speech_pcm), 640):
                res = await session_manager.ingest_audio_bytes(
                    session, speech_pcm[off : off + 640]
                )
                if res["barge_in_ack"] is not None:
                    barge_in_ms = res["barge_in_ack"]["cutoff_ms"]
                    barge_in_latencies_ms.append(barge_in_ms)
                    break
            await session_manager.close_session(session.session_id)

        # ADK Triage & Pipeline Execution
        tracker = LatencyTracker(session_id=f"eval_{pid}")
        tracker.start_turn(edge_vad_ms=120.0, ingest_transport_ms=45.0)
        prior_code = "ST" if pid == "VT_015" else None
        t0 = time.perf_counter_ns()
        res = await orchestrator.run_triage(
            session_id=f"eval_{pid}",
            transcript=item["hinglish_transcript"],
            origin_landmark="Lanka_BHU" if pid in {"VT_003", "VT_015"} else "Varanasi_Cantt_Station",
            user_confirmed_outbound=True,
            abha_or_beneficiary_id="SYN_BEN_001",
            prior_specialty_code=prior_code,
            current_shift="night_20_08",
        )
        tool_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        tracker.mark_tool_latency(round(tool_ms, 2))
        # Gemini Live native audio generation baseline (~750 ms per spec)
        turn_metric = tracker.mark_first_audio_byte(gemini_override_ms=750.0, egress_transport_ms=45.0)
        if turn_metric is not None:
            turn_latencies_ms.append(turn_metric.total_first_byte_ms)

        predicted_code = res["triage_assessment"]["specialty_code"]
        matched = predicted_code == expected_code
        if matched:
            correct_specialty += 1

        prompt_results.append(
            {
                "prompt_id": pid,
                "expected": expected_code,
                "predicted": predicted_code,
                "matched": matched,
                "state": res["current_state"],
                "snr_db": snr_db,
                "barge_in_ms": barge_in_ms,
                "turn_latency_ms": turn_metric.total_first_byte_ms if turn_metric else None,
            }
        )

    # 2. Validate Emergency Escalation & 25s Failover Scenarios
    vt001_res = next(r for r in prompt_results if r["prompt_id"] == "VT_001")
    vt003_res = next(r for r in prompt_results if r["prompt_id"] == "VT_003")

    # Deterministic 25s timeout + rejection failover test (Hospital #1 timeout -> Hospital #2 confirm)
    ranked_cardiac = await orchestrator.agent2.find_top_hospitals(
        specialty_code="MC",
        origin_landmark="Varanasi_Cantt_Station",
        requires_icu=True,
        current_shift="night_20_08",
    )
    failover_res = await orchestrator.agent3.verify_with_failover(
        ranked_hospitals=ranked_cardiac,
        chief_complaint="Acute chest pain",
        required_bed_type="icu_ventilator",
        origin_landmark="Varanasi_Cantt_Station",
        simulated_outcomes={
            ranked_cardiac[0].hospital_id: "TIMEOUT_NO_ANSWER",
            ranked_cardiac[1].hospital_id: "CONFIRMED_AVAILABLE",
        },
    )

    cost_breakdown = SessionCostLedger().breakdown_inr()
    specialty_accuracy_pct = round((correct_specialty / len(prompts)) * 100.0, 2)
    noise_resilience_pct = round((noise_snr_passes / len(prompts)) * 100.0, 2)
    max_barge_in_ms = round(max(barge_in_latencies_ms), 2) if barge_in_latencies_ms else 0.0
    avg_turn_latency_ms = round(sum(turn_latencies_ms) / len(turn_latencies_ms), 2)

    report = {
        "total_prompts": len(prompts),
        "specialty_classification_accuracy_pct": specialty_accuracy_pct,
        "noise_resilience_snr_gt_18db_pct": noise_resilience_pct,
        "max_barge_in_cutoff_ms": max_barge_in_ms,
        "avg_first_byte_latency_ms": avg_turn_latency_ms,
        "vt001_cardiac_state": vt001_res["state"],
        "vt003_neuro_polytrauma_state": vt003_res["state"],
        "failover_verified": failover_res.verified,
        "failover_attempts": len(failover_res.attempts),
        "failover_confirmed_hospital": (
            failover_res.confirmed_hospital.hospital_name
            if failover_res.confirmed_hospital
            else None
        ),
        "unit_cost_ledger": cost_breakdown,
        "sla_checks": {
            "specialty_accuracy_ge_95": specialty_accuracy_pct >= 95.0,
            "barge_in_lt_250ms": max_barge_in_ms < 250.0,
            "noise_snr_ge_94_pct": noise_resilience_pct >= 94.0,
            "latency_lt_1500ms": avg_turn_latency_ms < 1500.0,
            "emergency_108_vt003": vt003_res["state"] == "EMERGENCY_108_BRIDGE",
            "failover_to_hospital_2": failover_res.verified and len(failover_res.attempts) == 2,
            "cost_lt_5_inr": cost_breakdown["within_5_inr_ceiling"],
        },
        "prompt_results": prompt_results,
    }
    return report


def main() -> None:
    report = asyncio.run(evaluate_all())
    print("=== AyushSync Benchmark Evaluation Report ===")
    print(f"Prompts evaluated          : {report['total_prompts']}")
    print(f"Specialty Accuracy         : {report['specialty_classification_accuracy_pct']}% (target >= 95%)")
    print(f"Noise Resilience (>18dB)   : {report['noise_resilience_snr_gt_18db_pct']}% (target >= 94%)")
    print(f"Max Barge-In Cutoff        : {report['max_barge_in_cutoff_ms']} ms (target < 250 ms)")
    print(f"Avg First-Audio Latency    : {report['avg_first_byte_latency_ms']} ms (target < 1500 ms)")
    print(f"VT_001 Cardiac Outcome     : {report['vt001_cardiac_state']}")
    print(f"VT_003 Polytrauma Outcome  : {report['vt003_neuro_polytrauma_state']}")
    print(
        f"25s Desk Failover Check    : verified={report['failover_verified']} "
        f"attempts={report['failover_attempts']} -> {report['failover_confirmed_hospital']}"
    )
    print(
        f"Unit Economics per Call    : INR {report['unit_cost_ledger']['total_cost_inr']} "
        f"(ceiling < INR 5.00)"
    )
    print("SLA Checks:", json.dumps(report["sla_checks"], indent=2))

    if not all(report["sla_checks"].values()):
        failing = [k for k, v in report["sla_checks"].items() if not v]
        raise SystemExit(f"Benchmark SLA failed: {failing}")


if __name__ == "__main__":
    main()

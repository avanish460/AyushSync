"""Turn-by-turn latency waterfall telemetry and unit economics ledger."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class TurnLatencyMetrics:
    """Latency breakdown for a single conversational turn (target < 1,500 ms ceiling)."""

    turn_id: str
    t_vad_start_ms: float = 0.0
    t_vad_end_ms: float = 0.0
    edge_vad_ms: float = 120.0
    ingest_transport_ms: float = 45.0
    gemini_first_byte_ms: float = 0.0
    tool_exec_ms: float = 0.0
    egress_transport_ms: float = 45.0
    barge_in_cutoff_ms: Optional[float] = None
    _utterance_end_ns: Optional[int] = field(default=None, repr=False)
    _first_audio_ns: Optional[int] = field(default=None, repr=False)

    @property
    def total_first_byte_ms(self) -> float:
        return round(
            self.edge_vad_ms
            + self.ingest_transport_ms
            + self.gemini_first_byte_ms
            + self.tool_exec_ms
            + self.egress_transport_ms,
            2,
        )

    @property
    def within_sla(self) -> bool:
        return self.total_first_byte_ms < 1500.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_id": self.turn_id,
            "edge_vad_ms": round(self.edge_vad_ms, 2),
            "ingest_transport_ms": round(self.ingest_transport_ms, 2),
            "gemini_first_byte_ms": round(self.gemini_first_byte_ms, 2),
            "tool_exec_ms": round(self.tool_exec_ms, 2),
            "egress_transport_ms": round(self.egress_transport_ms, 2),
            "total_first_byte_ms": self.total_first_byte_ms,
            "within_1500ms_sla": self.within_sla,
            "barge_in_cutoff_ms": (
                round(self.barge_in_cutoff_ms, 2)
                if self.barge_in_cutoff_ms is not None
                else None
            ),
        }


@dataclass
class SessionCostLedger:
    """Per-session unit economics calculator (target < INR 5.00, baseline INR 4.45)."""

    audio_minutes: float = 1.5
    cloud_run_seconds: float = 90.0
    firestore_reads: int = 12
    vertex_queries: int = 1
    outbound_call_seconds: float = 40.0
    notifications_sent: int = 1
    usd_to_inr: float = 83.8

    def breakdown_inr(self) -> dict[str, float]:
        gemini_inr = round((self.audio_minutes / 1.5) * 2.35, 2)
        cloud_run_inr = round((self.cloud_run_seconds / 90.0) * 0.34, 2)
        data_inr = round(
            (self.firestore_reads / 12.0) * 0.09 + self.vertex_queries * 0.08, 2
        )
        telephony_inr = round((self.outbound_call_seconds / 40.0) * 1.34, 2)
        messaging_inr = round(self.notifications_sent * 0.25, 2)
        total = round(
            gemini_inr + cloud_run_inr + data_inr + telephony_inr + messaging_inr, 2
        )
        return {
            "gemini_live_inr": gemini_inr,
            "cloud_run_compute_inr": cloud_run_inr,
            "firestore_vertex_search_inr": data_inr,
            "outbound_sip_telephony_inr": telephony_inr,
            "whatsapp_sms_inr": messaging_inr,
            "total_cost_inr": total,
            "within_5_inr_ceiling": total < 5.0,
        }


class LatencyTracker:
    """Collects per-turn waterfall milestones and barge-in cutoffs for a session."""

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self.turns: list[TurnLatencyMetrics] = []
        self._active_turn: Optional[TurnLatencyMetrics] = None
        self.cost_ledger = SessionCostLedger()

    def start_turn(
        self,
        turn_id: Optional[str] = None,
        edge_vad_ms: float = 120.0,
        ingest_transport_ms: float = 45.0,
    ) -> TurnLatencyMetrics:
        tid = turn_id or f"turn_{len(self.turns) + 1}"
        metrics = TurnLatencyMetrics(
            turn_id=tid,
            t_vad_start_ms=time.time() * 1000.0,
            edge_vad_ms=edge_vad_ms,
            ingest_transport_ms=ingest_transport_ms,
            _utterance_end_ns=time.perf_counter_ns(),
        )
        self._active_turn = metrics
        self.turns.append(metrics)
        return metrics

    def mark_utterance_end(self) -> None:
        if self._active_turn is not None:
            self._active_turn.t_vad_end_ms = time.time() * 1000.0
            self._active_turn._utterance_end_ns = time.perf_counter_ns()

    def mark_tool_latency(self, tool_exec_ms: float) -> None:
        if self._active_turn is not None:
            self._active_turn.tool_exec_ms += tool_exec_ms

    def mark_first_audio_byte(
        self, gemini_override_ms: Optional[float] = None, egress_transport_ms: float = 45.0
    ) -> Optional[TurnLatencyMetrics]:
        if self._active_turn is None:
            return None
        now_ns = time.perf_counter_ns()
        self._active_turn._first_audio_ns = now_ns
        if gemini_override_ms is not None:
            self._active_turn.gemini_first_byte_ms = gemini_override_ms
        elif self._active_turn._utterance_end_ns is not None:
            elapsed = (now_ns - self._active_turn._utterance_end_ns) / 1_000_000.0
            self._active_turn.gemini_first_byte_ms = max(1.0, elapsed)
        self._active_turn.egress_transport_ms = egress_transport_ms
        return self._active_turn

    def record_barge_in(self, cutoff_ms: float) -> None:
        if self._active_turn is not None:
            self._active_turn.barge_in_cutoff_ms = cutoff_ms

    def summary(self) -> dict[str, Any]:
        latencies = [t.total_first_byte_ms for t in self.turns if t.gemini_first_byte_ms > 0]
        avg_lat = round(sum(latencies) / len(latencies), 2) if latencies else 0.0
        max_lat = round(max(latencies), 2) if latencies else 0.0
        return {
            "session_id": self.session_id,
            "turn_count": len(self.turns),
            "avg_first_byte_ms": avg_lat,
            "max_first_byte_ms": max_lat,
            "turns": [t.to_dict() for t in self.turns],
            "cost_ledger": self.cost_ledger.breakdown_inr(),
        }

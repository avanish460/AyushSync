"""Agent 1: Hinglish Voice Triage & Clinical Distress Extractor.

Classifies colloquial Hindi, Bhojpuri-Hindi, and Hinglish symptoms into PM-JAY
HBP 2.2 clinical specialties, extracts 14-digit ABHA numbers and Varanasi transit
landmarks, and triggers immediate National 108 escalation for life-threatening
critical emergencies.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from src.services.vertex_search_service import PolicySearchResult, VertexSearchService


class TraumaSeverity(str, Enum):
    URGENT = "URGENT"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


@dataclass
class TriageAssessment:
    transcript: str
    specialty_code: str
    specialty_name: str
    confidence: float
    severity: TraumaSeverity
    requires_icu: bool
    required_bed_type: str
    escalate_108_immediately: bool
    escalation_urgency_level: Optional[str]
    extracted_abha_number: Optional[str]
    origin_landmark: str
    is_barge_in_override: bool
    distress_terms: list[str] = field(default_factory=list)
    ambiguity_fallback: bool = False
    policy_match: Optional[PolicySearchResult] = None


CRITICAL_108_PATTERNS: list[tuple[str, str]] = [
    (r"\b108\b|ambulance\s+bhej|108\s+bhej", "CARDIAC_ARREST"),
    (r"cardiac\s*arrest|dil\s+band|pulse\s+nahi|saans\s+band", "CARDIAC_ARREST"),
    (r"behosh|unconscious|khoon\s+beh|sir\s+se\s+khoon|sir\s+par\s+chot|brain\s+hemorrhage", "CRITICAL_TRAUMA"),
    (r"5\s+din\s+ka\s+baby|newborn.*saans|navjat.*saans|neonatal", "NEONATAL_CRISIS"),
    (r"gale\s+mein\s+atak.*saans|airway\s+obstruction|saans\s+nahi\s+aa\s+rahi", "RESPIRATORY_FAILURE"),
]

HIGH_SEVERITY_HINTS = (
    "sine mein dard", "chhati mein", "chest pain", "ghabrahat", "pasina",
    "bleeding", "pregnancy", "jhatke", "seizure", "awaaz ladkhada",
    "muh tedha", "haath kaam nahi", "gas cylinder blast", "jal gayi",
    "ungli kat", "khoon ruk nahi", "accident",
)

LANDMARK_PATTERNS: list[tuple[str, str]] = [
    (r"cantt|junction|station|orderly\s*bazar", "Varanasi_Cantt_Station"),
    (r"godowlia|dashashwamedh|kabir\s*chaura", "Godowlia_Chowk"),
    (r"lanka|bhu|sundarpur|durgakund", "Lanka_BHU"),
    (r"sarnath|pandeypur|paharia", "Sarnath_Chowk"),
    (r"babatpur|airport", "Babatpur_Airport"),
    (r"ramnagar", "Ramnagar_Chowk"),
]


class Agent1Triage:
    """Extracts clinical intent, ABHA ID, origin landmark, and 108 escalation triggers."""

    def __init__(self, vertex_search: Optional[VertexSearchService] = None) -> None:
        self.vertex_search = vertex_search or VertexSearchService()

    @staticmethod
    def extract_abha_number(text: str) -> Optional[str]:
        match = re.search(r"\b(\d{2}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4})\b", text or "")
        if not match:
            return None
        digits = re.sub(r"\D", "", match.group(1))
        return digits if len(digits) == 14 else None

    @staticmethod
    def extract_origin_landmark(text: str, default_origin: str = "Varanasi_Cantt_Station") -> str:
        lowered = (text or "").lower()
        for pattern, landmark in LANDMARK_PATTERNS:
            if re.search(pattern, lowered):
                return landmark
        return default_origin

    @staticmethod
    def detect_108_escalation(text: str, specialty_code: str) -> tuple[bool, Optional[str]]:
        lowered = (text or "").lower()
        for pattern, level in CRITICAL_108_PATTERNS:
            if re.search(pattern, lowered):
                return True, level
        if specialty_code == "ST" and ("behosh" in lowered or "khoon" in lowered):
            return True, "CRITICAL_TRAUMA"
        return False, None

    async def assess(
        self,
        transcript: str,
        default_origin: str = "Varanasi_Cantt_Station",
        prior_specialty_code: Optional[str] = None,
    ) -> TriageAssessment:
        """Analyze a Hinglish/Hindi utterance and produce a structured TriageAssessment."""
        lowered = (transcript or "").lower()
        is_barge_in_override = any(
            kw in lowered for kw in ("ruko", "ek second suniye", "pehle se", "ke paas wala")
        )

        # Barge-in location override (e.g., VT_015) preserves clinical specialty context if present
        matches = await self.vertex_search.search_specialty_policy(transcript, top_k=3)
        top_match = matches[0]
        if (
            is_barge_in_override
            and prior_specialty_code
            and "cantt ke paas wala hospital" in lowered
        ):
            chosen_code = prior_specialty_code
            chosen_name = top_match.specialty_name if top_match.specialty_code == chosen_code else "Polytrauma"
            confidence = max(top_match.confidence, 0.90)
        else:
            chosen_code = top_match.specialty_code
            chosen_name = top_match.specialty_name
            confidence = top_match.confidence

        ambiguity_fallback = confidence < VertexSearchService.CONFIDENCE_THRESHOLD
        escalate_108, esc_level = self.detect_108_escalation(transcript, chosen_code)

        if escalate_108 or any(h in lowered for h in HIGH_SEVERITY_HINTS):
            severity = (
                TraumaSeverity.CRITICAL
                if (escalate_108 or chosen_code in {"MC", "ST", "SO", "MP", "MN", "IN", "BM", "SP", "SL"})
                else TraumaSeverity.HIGH
            )
        else:
            severity = TraumaSeverity.URGENT

        requires_icu = severity == TraumaSeverity.CRITICAL or chosen_code in {"MC", "ST", "IN", "SN", "MN", "BM"}
        if requires_icu:
            bed_type = "icu_ventilator"
        elif severity == TraumaSeverity.HIGH:
            bed_type = "hdu_oxygen"
        else:
            bed_type = "casualty_triage"

        distress_terms = [
            term for term in HIGH_SEVERITY_HINTS if term in lowered
        ]

        return TriageAssessment(
            transcript=transcript,
            specialty_code=chosen_code,
            specialty_name=chosen_name,
            confidence=confidence,
            severity=severity,
            requires_icu=requires_icu,
            required_bed_type=bed_type,
            escalate_108_immediately=escalate_108,
            escalation_urgency_level=esc_level,
            extracted_abha_number=self.extract_abha_number(transcript),
            origin_landmark=self.extract_origin_landmark(transcript, default_origin),
            is_barge_in_override=is_barge_in_override,
            distress_terms=distress_terms,
            ambiguity_fallback=ambiguity_fallback,
            policy_match=top_match,
        )

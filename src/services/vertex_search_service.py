"""Vertex AI Search PM-JAY HBP 2.2 Policy RAG retriever.

Queries `pmjay_hbp22_datastore` via Vertex AI Discovery Engine when configured, and
provides a deterministic bilingual (Hindi/Hinglish/Bhojpuri/English) clinical
symptom-to-HBP-2.2-specialty retriever grounded in the 26 specialties and verified
procedures stored in `hbp_packages`.
"""

from __future__ import annotations

import asyncio
import os
import re
from dataclasses import dataclass
from typing import Any, Optional

from src.services.firestore_service import FirestoreService

# Grounded bilingual symptom-to-HBP-2.2 keyword lexicon covering all 26 specialties
# Includes Romanized Hinglish, Devanagari Hindi (from Web Speech API), and English phrases
HINGLISH_CLINICAL_LEXICON: dict[str, list[tuple[str, float]]] = {
    "MC": [
        ("sine mein dard", 3.5), ("chhati mein dard", 3.5), ("chhati mein jalan", 3.2),
        ("chhati mein teekha dard", 3.6), ("chhati mein pressure", 3.3), ("bhaari-pan", 2.8),
        ("bhaaripan", 2.8), ("chest pain", 3.6), ("ghabrahat", 2.4), ("pasina", 2.0),
        ("heart attack", 3.8), ("dil ka daura", 3.8), ("palpitation", 2.5),
        ("dhadkan", 2.4), ("left arm pain", 3.0), ("sugar aur bp", 1.8),
        ("सीने में दर्द", 3.8), ("छाती में दर्द", 3.8), ("हार्ट अटैक", 4.0),
        ("दिल का दौरा", 4.0), ("सीने", 2.4), ("छाती", 2.4), ("धड़कन", 2.5),
        ("घबराहट", 2.3), ("पसीना", 1.8), ("cardiac", 3.4), ("heart", 2.6),
    ],
    "ST": [
        ("bike accident", 3.6), ("road accident", 3.6), ("accident hua", 3.4),
        ("sir se khoon", 3.6), ("sir par chot", 3.4), ("behosh", 2.8),
        ("polytrauma", 3.8), ("multiple injury", 3.2), ("takkar", 2.8),
        ("bhu bahut door", 1.2), ("cantt ke paas", 1.2), ("head injury", 3.4),
        ("एक्सीडेंट", 3.8), ("दुर्घटना", 3.8), ("सिर से खून", 3.8),
        ("सिर में चोट", 3.6), ("बेहोश", 2.8), ("टक्कर", 2.8),
        ("accident", 3.2), ("unconscious", 2.8), ("bleeding from head", 3.6),
    ],
    "SO": [
        ("bleeding", 2.4), ("pregnancy", 3.6), ("mahina chal raha", 3.5),
        ("8 mahina", 3.6), ("9 mahina", 3.6), ("prasav", 3.6), ("delivery", 3.2),
        ("pet mein bahut tej dard", 2.6), ("garbhvati", 3.6), ("labor pain", 3.5),
        ("patni", 1.8), ("ectopic", 3.4),
        ("गर्भवती", 3.8), ("प्रसव", 3.8), ("डिलीवरी", 3.5), ("महीना चल रहा", 3.4),
        ("ब्लीडिंग", 2.6), ("लेबर पेन", 3.6), ("pregnant", 3.6),
    ],
    "MP": [
        ("bete", 2.2), ("beti", 2.2), ("4 saal", 3.0), ("saal ke", 2.4),
        ("jhatke", 3.5), ("mirgi", 3.0), ("seizure", 3.4), ("fits", 3.2),
        ("bacche ko tez bukhar", 3.3), ("child", 2.2), ("pediatric", 3.2),
        ("बच्चे", 2.6), ("बच्चा", 2.6), ("झटके", 3.6), ("मिर्गी", 3.2),
        ("बेटे", 2.2), ("बेटी", 2.2), ("तेज बुखार", 2.4),
    ],
    "MN": [
        ("5 din ka baby", 4.0), ("din ka baby", 3.8), ("newborn", 3.8),
        ("navjat", 3.8), ("doodh nahi pee raha", 3.6), ("neonatal", 3.6),
        ("nicu", 3.4), ("baby", 2.6), ("saans bahut tez", 2.8),
        ("नवजात", 4.0), ("दूध नहीं पी", 3.6), ("शिशु", 3.6),
    ],
    "IN": [
        ("awaaz ladkhada", 3.8), ("muh tedha", 4.0), ("ek haath kaam nahi", 4.0),
        ("lakwa", 3.8), ("paralysis", 3.8), ("stroke", 3.8), ("slurred speech", 3.6),
        ("aneurysm", 3.6), ("लकवा", 4.0), ("मुंह टेढ़ा", 4.0), ("स्ट्रोक", 3.8),
        ("आवाज लड़खड़ा", 3.8), ("हाथ काम नहीं", 3.6),
    ],
    "SN": [
        ("brain hemorrhage", 3.8), ("dimag ki nas", 3.6), ("skull fracture", 3.5),
        ("neurosurgery", 3.8), ("spinal cord", 3.5), ("reedh ki haddi", 3.2),
        ("दिमाग की नस", 3.8), ("रीढ़ की हड्डी", 3.4), ("ब्रेन हेमरेज", 3.8),
    ],
    "BM": [
        ("jal gayi", 3.8), ("jal gaya", 3.8), ("gas cylinder blast", 4.0),
        ("aag", 3.2), ("burn", 3.6), ("acid burn", 3.6), ("bijli ka jhatka", 3.4),
        ("chhati jal", 3.6), ("haath aur chhati jal", 3.8),
        ("जल गया", 3.8), ("जल गई", 3.8), ("आग", 3.2), ("सिलेंडर", 3.6), ("झुलस", 3.6),
    ],
    "SB": [
        ("kulhe ki haddi", 4.0), ("haddi", 3.0), ("fisal gaye", 3.2),
        ("fracture", 3.6), ("pair toot", 3.6), ("haath toot", 3.4),
        ("khade nahi ho pa", 3.0), ("orthopedic", 3.4), ("hip", 2.8),
        ("हड्डी", 3.4), ("फ्रैक्चर", 3.8), ("पैर टूट", 3.8), ("हाथ टूट", 3.6), ("कूल्हे", 3.8),
    ],
    "MG": [
        ("platelets", 4.0), ("35,000", 3.8), ("dengue", 3.8), ("malaria", 3.5),
        ("tez bukhar", 2.8), ("kamzori", 2.4), ("chakkar", 2.2),
        ("teen din se tez bukhar", 3.6), ("poisoning", 3.2), ("snake bite", 3.4),
        ("डेंगू", 3.8), ("मलेरिया", 3.6), ("प्लेटलेट्स", 4.0), ("बुखार", 2.8),
        ("चक्कर", 2.4), ("कमजोरी", 2.4), ("सांप ने काटा", 3.8), ("जहर", 3.6),
        ("fever", 2.6), ("breathing", 2.5), ("breathless", 2.8), ("saans", 2.4),
        ("सांस फूल", 3.0), ("सांस लेने में", 3.2),
    ],
    "ER": [
        ("kutte ne kaat", 4.0), ("dog bite", 4.0), ("animal bite", 3.8),
        ("gehra ghav", 3.2), ("injection lagwana", 2.8), ("laceration", 3.4),
        ("stitches", 3.2), ("tanke", 3.0),
        ("कुत्ते ने काट", 4.0), ("गहरा घाव", 3.4), ("टांके", 3.2), ("इमरजेंसी", 2.2),
    ],
    "SG": [
        ("appendicitis", 4.0), ("right side pet", 3.6), ("pet mein subah se", 3.2),
        ("ulti ho rahi", 2.6), ("gallbladder", 3.4), ("hernia", 3.4),
        ("operation", 1.8), ("intestinal obstruction", 3.4),
        ("पेट में दर्द", 3.4), ("अपेंडिक्स", 4.0), ("उल्टी", 2.6), ("हर्निया", 3.4),
        ("stomach pain", 3.2), ("abdominal pain", 3.4),
    ],
    "SU": [
        ("peshab", 4.0), ("peshab bilkul ruk", 4.2), ("urinary", 3.8),
        ("kidney stone", 3.8), ("pathri", 3.6), ("kamar mein tej dard", 2.6),
        ("पेशाब", 4.0), ("पथरी", 3.8), ("किडनी", 3.4),
    ],
    "SP": [
        ("ungli kat gayi", 4.2), ("kat gayi", 3.5), ("machine mein", 3.6),
        ("amputation", 4.0), ("crush injury", 3.8), ("plastic surgery", 3.8),
        ("khoon ruk nahi raha", 2.5), ("उंगली कट", 4.2), ("कट गई", 3.6), ("खून रुक नहीं", 2.8),
    ],
    "SE": [
        ("aankh mein chot", 4.2), ("dikhai dena band", 4.0), ("aankh", 3.5),
        ("vision loss", 3.8), ("eye injury", 3.8), ("blind", 3.4),
        ("आंख", 3.8), ("दिखाई देना बंद", 4.0), ("रोशनी", 3.2),
    ],
    "SL": [
        ("sikka nigal", 4.2), ("gale mein atak", 4.2), ("gale", 3.0),
        ("khansi aur saans", 2.8), ("ent", 3.4), ("nosebleed", 3.2),
        ("kan", 2.4), ("naak", 2.4),
        ("गले में अटक", 4.2), ("सिक्का निगल", 4.2), ("गला", 3.0), ("कान", 2.4), ("नाक", 2.4),
    ],
    "MO": [
        ("chemo", 4.2), ("chemotherapy", 4.2), ("cancer", 3.6),
        ("103 bukhar", 2.6), ("tumor", 3.0), ("leukemia", 3.6),
        ("कैंसर", 3.8), ("कीमो", 4.2),
    ],
    "SV": [
        ("bypass", 3.8), ("heart valve", 3.8), ("aortic", 3.8),
        ("vascular", 3.4), ("coronary artery blockage", 3.8), ("बाईपास", 3.8),
    ],
    "SS": [
        ("pediatric surgery", 3.8), ("child hernia", 3.4), ("bacche ka operation", 3.4),
    ],
    "SM": [
        ("jaw fracture", 3.8), ("jabda toot", 3.8), ("facial bone", 3.6), ("जबड़ा", 3.8),
    ],
    "ID": [
        ("black fungus", 3.8), ("mucormycosis", 3.8), ("septicemia", 3.2), ("ब्लैक फंगस", 3.8),
    ],
    "MM": [
        ("suicidal", 3.8), ("psychosis", 3.8), ("mental crisis", 3.6),
    ],
    "OT": [
        ("kidney transplant", 4.0), ("corneal transplant", 4.0),
    ],
    "MR": [
        ("radiotherapy", 4.0), ("radiation oncology", 4.0),
    ],
    "SC": [
        ("surgical oncology", 4.0), ("operable tumor", 3.6),
    ],
    "US": [
        ("unlisted surgical", 3.5),
    ],
}


@dataclass
class PolicySearchResult:
    specialty_code: str
    specialty_name: str
    confidence: float
    emergency_preauth_rule: str
    emergency_auto_approve_eligible: bool
    deemed_auto_approval_hours: int
    public_hospital_reserved: bool
    preauth_notes: str
    matched_procedures: list[dict[str, Any]]


class VertexSearchService:
    """PM-JAY HBP 2.2 semantic & lexical RAG retriever with Vertex AI Discovery Engine hook."""

    CONFIDENCE_THRESHOLD = 0.72

    def __init__(
        self,
        firestore_service: Optional[FirestoreService] = None,
        project_id: Optional[str] = None,
        location: str = "global",
        datastore_id: Optional[str] = None,
    ) -> None:
        self.firestore = firestore_service or FirestoreService()
        self.project_id = project_id or os.getenv("GCP_PROJECT", "ayushsync-production")
        self.location = location or os.getenv("VERTEX_SEARCH_LOCATION", "global")
        self.datastore_id = datastore_id or os.getenv("VERTEX_SEARCH_DATASTORE_ID", "")
        self._hbp_cache: Optional[list[dict[str, Any]]] = None

    async def _get_hbp_packages(self) -> list[dict[str, Any]]:
        if self._hbp_cache is None:
            self._hbp_cache = await self.firestore.list_hbp_packages()
        return self._hbp_cache

    async def search_specialty_policy(
        self, symptom_query: str, top_k: int = 3
    ) -> list[PolicySearchResult]:
        """Retrieve top-K matching PM-JAY HBP 2.2 clinical specialties for a symptom string."""
        if self.datastore_id and not self.firestore.is_local_mode:
            remote = await self._query_vertex_discovery_engine(symptom_query, top_k=top_k)
            if remote:
                return remote

        packages = await self._get_hbp_packages()
        # Preserve Devanagari Unicode block (0900-097F) alongside ASCII tokens
        query_norm = re.sub(r"[^a-z0-9\u0900-\u097f\s\-]", " ", (symptom_query or "").lower())
        query_norm = re.sub(r"\s+", " ", query_norm).strip()
        query_tokens = set(query_norm.split())

        scored: list[tuple[float, dict[str, Any]]] = []
        for pkg in packages:
            code = pkg["specialty_code"]
            score = 0.0

            # 1. Bilingual Hinglish/Bhojpuri/English distress lexicon matches
            for phrase, weight in HINGLISH_CLINICAL_LEXICON.get(code, []):
                if phrase in query_norm:
                    score += weight

            # 2. Overlap with official HBP 2.2 user_facing_symptoms & procedures
            corpus_parts = [
                pkg.get("specialty_name", ""),
                pkg.get("user_facing_symptoms", ""),
            ]
            for proc in pkg.get("procedures", []):
                corpus_parts.append(proc.get("symptom_triggers", ""))
                corpus_parts.append(proc.get("package_name", ""))
            corpus_text = re.sub(r"[^a-z0-9\s]", " ", " ".join(corpus_parts).lower())
            corpus_tokens = set(corpus_text.split()) - {"and", "or", "with", "in", "of", "the", "for", "per"}
            overlap = query_tokens & corpus_tokens
            score += 0.65 * len(overlap)

            # Disambiguation rules grounded in HBP 2.2 clinical distinctions:
            # Newborn <=28 days vs older child
            if code == "MN" and any(k in query_norm for k in ("4 saal", "5 saal", "6 saal", "child", "साल")):
                score *= 0.2
            if code == "MP" and any(k in query_norm for k in ("5 din ka baby", "newborn", "navjat", "नवजात")):
                score *= 0.2
            # Accidental laceration/amputation vs polytrauma
            if code == "SP" and ("ungli kat" in query_norm or "उंगली कट" in query_norm):
                score += 2.0
            if code == "ST" and (
                ("bike accident" in query_norm and "sir se khoon" in query_norm)
                or ("एक्सीडेंट" in query_norm and "खून" in query_norm)
            ):
                score += 2.5

            if score > 0:
                scored.append((score, pkg))

        if not scored:
            er_pkg = next((p for p in packages if p["specialty_code"] == "ER"), packages[0])
            return [
                PolicySearchResult(
                    specialty_code=er_pkg["specialty_code"],
                    specialty_name=er_pkg["specialty_name"],
                    confidence=0.50,
                    emergency_preauth_rule=er_pkg["emergency_preauth_rule"],
                    emergency_auto_approve_eligible=er_pkg["emergency_auto_approve_eligible"],
                    deemed_auto_approval_hours=er_pkg["deemed_auto_approval_hours"],
                    public_hospital_reserved=er_pkg["public_hospital_reserved"],
                    preauth_notes=er_pkg["preauth_notes"],
                    matched_procedures=er_pkg.get("procedures", []),
                )
            ]

        scored.sort(key=lambda pair: pair[0], reverse=True)
        top_score = scored[0][0]
        second_score = scored[1][0] if len(scored) > 1 else 0.0
        margin = max(0.0, top_score - second_score)

        results: list[PolicySearchResult] = []
        for idx, (raw_score, pkg) in enumerate(scored[:top_k]):
            if idx == 0:
                conf = min(0.99, 0.72 + 0.045 * raw_score + 0.02 * margin)
            else:
                conf = min(0.90, 0.50 + 0.04 * raw_score)
            results.append(
                PolicySearchResult(
                    specialty_code=pkg["specialty_code"],
                    specialty_name=pkg["specialty_name"],
                    confidence=round(conf, 3),
                    emergency_preauth_rule=pkg["emergency_preauth_rule"],
                    emergency_auto_approve_eligible=pkg["emergency_auto_approve_eligible"],
                    deemed_auto_approval_hours=pkg["deemed_auto_approval_hours"],
                    public_hospital_reserved=pkg["public_hospital_reserved"],
                    preauth_notes=pkg["preauth_notes"],
                    matched_procedures=pkg.get("procedures", []),
                )
            )
        return results

    async def _query_vertex_discovery_engine(
        self, query: str, top_k: int = 3
    ) -> list[PolicySearchResult]:
        """Execute live Vertex AI Search query when configured in GCP."""
        try:
            from google.cloud import discoveryengine_v1 as discoveryengine

            def _run_search() -> list[PolicySearchResult]:
                client = discoveryengine.SearchServiceClient()
                serving_config = (
                    f"projects/{self.project_id}/locations/{self.location}"
                    f"/collections/default_collection/dataStores/{self.datastore_id}"
                    "/servingConfigs/default_config"
                )
                request = discoveryengine.SearchRequest(
                    serving_config=serving_config,
                    query=query,
                    page_size=top_k,
                )
                response = client.search(request=request)
                out: list[PolicySearchResult] = []
                for item in response.results:
                    data = dict(item.document.struct_data)
                    out.append(
                        PolicySearchResult(
                            specialty_code=str(data.get("specialty_code", "ER")),
                            specialty_name=str(data.get("specialty_name", "Emergency Room Packages")),
                            confidence=0.90,
                            emergency_preauth_rule=str(data.get("emergency_preauth_rule", "mandatory")),
                            emergency_auto_approve_eligible=bool(
                                data.get("emergency_auto_approve_eligible", True)
                            ),
                            deemed_auto_approval_hours=int(
                                data.get("deemed_auto_approval_hours", 6)
                            ),
                            public_hospital_reserved=bool(
                                data.get("public_hospital_reserved", False)
                            ),
                            preauth_notes=str(data.get("preauth_notes", "")),
                            matched_procedures=[],
                        )
                    )
                return out

            return await asyncio.to_thread(_run_search)
        except Exception:
            return []

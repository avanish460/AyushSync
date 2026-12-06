"""Conversational reasoning brain for AyushSync.

Routes caller utterances across:
  1. Emergency Triage Pipeline (4-Agent ADK + LangGraph)
  2. Grounded Firestore / PM-JAY Database QA
  3. Live Internet Search (`WebSearchService`) for healthcare/PM-JAY info not in DB
  4. Strict Out-of-Scope Refusal for non-healthcare queries
  5. Optional LLM synthesis (Gemini / Vertex AI / OpenAI-compatible) when available
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Optional

import httpx

from src.adk_agents.agent1_triage import (
    HIGH_SEVERITY_HINTS,
    LANDMARK_PATTERNS,
    NEAREST_HINTS,
    NON_CLINICAL_GREETINGS,
    Agent1Triage,
)
from src.adk_agents.state_machine import AyushSyncOrchestrator
from src.services.firestore_service import mask_abha
from src.services.language_utils import detect_user_language
from src.services.nearby_hospital_service import NearbyHospitalService
from src.services.vertex_llm import generate_vertex_json
from src.services.vertex_search_service import HINGLISH_CLINICAL_LEXICON
from src.services.web_search_service import WebSearchHit, WebSearchService

GENERIC_HOSPITAL_NAME_TOKENS = {
    "hospital", "hospitals", "centre", "center", "clinic", "medical",
    "institute", "nursing", "multispecialty", "superspecialty", "super",
    "specialty", "speciality", "government", "district", "divisional",
    "public", "private", "trust", "memorial", "care", "health", "varanasi",
    "college", "research", "trauma", "emergency", "urban", "community",
    "indian",
}

NEARBY_OPEN_LOCATION_WORDS = (
    "near", "nearest", "nearby", "closest", "around me", "to me",
    "paas", "nazdeek", "aaspas", "aas paas", "नजदीक", "पास", "आसपास",
)
NEARBY_OPEN_STATUS_WORDS = (
    "open", "khula", "khuli", "24x7", "24/7", "right now", "abhi", "खुला", "खुली",
)
ASSISTANCE_CLARIFY_KEYWORDS = (
    "help", "assist", "madad", "bimaar", "bimari", "sick", "unwell", "tabiyat",
    "takleef", "problem", "issue", "checkup", "hospital chahiye", "need hospital",
    "need a hospital", "doctor chahiye", "need doctor", "need a doctor",
    "patient hai", "मदद", "बीमार", "तबीयत", "तकलीफ", "दिखाना है",
)

HEALTHCARE_OR_PMJAY_KEYWORDS = (
    "ayushman", "pmjay", "pm-jay", "abha", "hbp", "hospital", "doctor", "nurse",
    "bed", "icu", "ventilator", "ambulance", "108", "102", "emergency", "medical",
    "health", "clinic", "patient", "symptom", "disease", "medicine", "tablet",
    "fever", "pain", "dard", "bukhar", "bleeding", "khoon", "injury", "chot",
    "accident", "heart", "cardiac", "stroke", "paralysis", "burn", "fracture",
    "dengue", "malaria", "covid", "diabetes", "bp", "blood", "oxygen", "first aid",
    "surgery", "operation", "preauth", "pre-auth", "card", "insurance", "claim",
    "varanasi", "bhu", "heritage", "apex", "ddu", "helpline", "treatment",
    "अस्पताल", "डॉक्टर", "आयुष्मान", "एंबुलेंस", "इलाज", "दवा", "बुखार", "दर्द", "बीमारी",
)

OUT_OF_SCOPE_KEYWORDS = (
    "cricket", "ipl", "football", "fifa", "match", "score", "weather", "rain",
    "temperature", "forecast", "movie", "song", "music", "actor", "bollywood",
    "hollywood", "stock", "bitcoin", "crypto", "share price", "nifty", "sensex",
    "python", "javascript", "java", "html", "code", "programming", "algorithm",
    "recipe", "cook", "biryani", "pizza", "joke", "poem", "story", "riddle",
    "election", "prime minister", "president", "capital of", "homework", "math",
    "क्रिकेट", "मौसम", "गाना", "फिल्म", "रेसिपी", "चुटकुला", "चुनाव",
)

DB_QUERY_TRIGGERS = (
    "how many", "kitne", "kitni", "list", "which hospital", "kaun se hospital",
    "tell me about", "details of", "about ", "phone number", "contact", "address",
    "covered", "coverage", "package", "specialties", "specialty", "wallet",
    "balance", "on duty", "available beds", "beds free", "kaun doctor",
    "जानकारी", "कितने बेड", "लिस्ट", "नंबर", "पता",
)

EMERGENCY_ACTION_TRIGGERS = (
    "dard", "pain", "khoon", "bleed", "accident", "behosh", "unconscious",
    "chot", "jhatke", "seizure", "fits", "jal ", "burn", "fracture", "toot",
    "bite", "kaat", "pregnant", "pregnancy", "prasav", "labor", "deliver",
    "saans", "breath", "heart attack", "dil ka daura", "lakwa", "stroke",
    "platelets", "poison", "snake", "108", "ambulance", "patient", "mer papa",
    "mere papa", "meri patni", "mere bete", "bachao", "turant", "urgent",
    "emergency", "nearest", "ke paas wala", "hospital chahiye", "bed chahiye",
    "दर्द", "खून", "बेहोश", "एक्सीडेंट", "दुर्घटना", "चोट", "झटके", "जल",
    "सांस", "अस्पताल चाहिए", "एंबुलेंस",
)


class ConversationalBrain:
    """Routes multi-turn conversations intelligently across Triage, Firestore DB, Web Search & Scope Guard."""

    def __init__(
        self,
        orchestrator: AyushSyncOrchestrator,
        web_search: Optional[WebSearchService] = None,
        nearby_hospitals: Optional[NearbyHospitalService] = None,
    ) -> None:
        self.orchestrator = orchestrator
        self.firestore = orchestrator.firestore
        self.web_search = web_search or WebSearchService()
        self.nearby_hospitals = nearby_hospitals or NearbyHospitalService(self.firestore)
        self._gemini_disabled = False

    def _has_clinical_lexicon_hit(self, lowered: str) -> bool:
        for phrases in HINGLISH_CLINICAL_LEXICON.values():
            for phrase, _ in phrases:
                if phrase in lowered:
                    return True
        return False

    def _is_out_of_scope(self, text: str) -> bool:
        lowered = (text or "").lower()
        has_health_term = any(k in lowered for k in HEALTHCARE_OR_PMJAY_KEYWORDS) or self._has_clinical_lexicon_hit(lowered)
        if has_health_term:
            return False
        if any(k in lowered for k in OUT_OF_SCOPE_KEYWORDS):
            return True
        # General trivia / non-medical question without any healthcare/hospital context
        if re.search(r"\b(who is|what is the capital|write a |solve |calculate |translate )\b", lowered):
            return True
        return False

    def _is_db_query(self, text: str) -> bool:
        lowered = (text or "").lower()
        if any(t in lowered for t in DB_QUERY_TRIGGERS):
            # Avoid stealing active emergency reports like "my dad has chest pain, need urgent hospital"
            if any(e in lowered for e in ("mere papa", "meri patni", "mere bete", "accident", "behosh", "bleeding", "khoon", "dard ho raha", "दर्द हो रहा")):
                return False
            return True
        return False

    def _is_emergency_triage(self, text: str, prior_specialty_code: Optional[str]) -> bool:
        lowered = (text or "").lower()
        if prior_specialty_code and any(k in lowered for k in NEAREST_HINTS):
            return True
        if any(h in lowered for h in HIGH_SEVERITY_HINTS):
            return True
        if any(t in lowered for t in EMERGENCY_ACTION_TRIGGERS):
            return True
        # Never route hospital-discovery / nearby-open checks to active clinical triage if no symptom was reported
        if self._is_nearby_open_hospital_query(lowered):
            return False
        if self._has_clinical_lexicon_hit(lowered) and not any(
            q in lowered for q in ("what is ", "symptoms of ", "how to prevent", "first aid", "covered", "kya hota hai")
        ):
            return True
        return False

    def _is_nearby_open_hospital_query(self, text: str) -> bool:
        """Detect queries asking to find/check nearby open hospitals without an acute symptom."""
        lowered = (text or "").lower()
        has_facility_word = any(k in lowered for k in ("hospital", "clinic", "अस्पताल"))
        if not has_facility_word:
            return False
        has_near_or_open = any(w in lowered for w in NEARBY_OPEN_LOCATION_WORDS) or any(
            w in lowered for w in NEARBY_OPEN_STATUS_WORDS
        )
        if not has_near_or_open:
            return False
        if any(h in lowered for h in HIGH_SEVERITY_HINTS) or self._has_clinical_lexicon_hit(lowered):
            return False
        acute_words = (
            "accident", "108", "ambulance", "bleeding", "khoon", "behosh",
            "dard", "pain", "bukhar", "fever", "fracture", "burn", "stroke",
        )
        return not any(w in lowered for w in acute_words)

    def _is_vague_assistance_request(self, text: str) -> bool:
        """Detect callers asking for help/hospital/sick relative without naming symptoms yet."""
        lowered = (text or "").lower()
        if self._is_nearby_open_hospital_query(lowered) or self._is_db_query(lowered):
            return False
        has_assist_cue = any(
            re.search(rf"\b{re.escape(w)}\b", lowered) if w.isascii() and " " not in w else (w in lowered)
            for w in ASSISTANCE_CLARIFY_KEYWORDS
        )
        if not has_assist_cue:
            return False
        if any(h in lowered for h in HIGH_SEVERITY_HINTS) or self._has_clinical_lexicon_hit(lowered):
            return False
        specific_symptom_words = (
            "dard", "pain", "bukhar", "fever", "khoon", "bleed", "accident",
            "behosh", "unconscious", "fracture", "toot", "burn", "jal", "stroke",
            "lakwa", "108", "ambulance", "saans", "breath", "seizure", "jhatke",
            "fits", "dengue", "malaria", "bite", "kaat", "pregnant", "delivery",
            "chest", "heart", "cardiac", "head", "sir ", "pet ", "stomach", "chakkar",
            "vomit", "ulti", "sugar", "bp", "poison", "दर्द", "बुखार", "खून",
            "दुर्घटना", "बेहोश", "सांस", "चक्कर",
        )
        return not any(w in lowered for w in specific_symptom_words)

    async def _try_llm_json(
        self,
        user_text: str,
        history: list[dict[str, str]],
        system_instruction: str,
        timeout_seconds: float = 3.5,
    ) -> Optional[dict[str, Any]]:
        """Invoke Vertex AI Gemini (or funded API / OpenAI fallback) asynchronously."""
        if self._gemini_disabled:
            return None
        history_lines = "\n".join(
            f"{m.get('role', 'user').upper()}: {m.get('text', '')}" for m in history[-8:]
        )
        prompt = f"Conversation history:\n{history_lines}\n\nLatest user message: {user_text}"
        return await generate_vertex_json(
            prompt=prompt,
            system_instruction=system_instruction,
            timeout_seconds=timeout_seconds,
        )

    async def _polish_reply_with_vertex(
        self,
        stage_label: str,
        user_text: str,
        history: list[dict[str, str]],
        grounded_facts: Any,
        fallback_reply: str,
        response_language: str,
    ) -> str:
        """Let Vertex AI Gemini phrase a natural response using ONLY verified facts."""
        if self._gemini_disabled:
            return fallback_reply
        lang_label = "natural Indian English" if response_language == "en" else "natural code-switched Hinglish (Roman script)"
        res = await self._try_llm_json(
            user_text=user_text,
            history=history,
            system_instruction=(
                f"You are AyushSync, an empathetic emergency healthcare assistant in Varanasi. "
                f"Stage: {stage_label}. Reply in {lang_label} (1-3 concise sentences suitable for spoken voice). "
                f"Use ONLY the verified facts below; never invent hospital names, bed counts, or phone numbers.\n"
                f"Verified facts: {json.dumps(grounded_facts, ensure_ascii=False)}\n"
                f"Draft fallback reply: {fallback_reply}\n"
                f'Return JSON: {{"reply": "..."}}.'
            ),
            timeout_seconds=2.5,
        )
        if res and isinstance(res.get("reply"), str) and res["reply"].strip():
            return res["reply"].strip()
        return fallback_reply

    async def _answer_from_database(
        self,
        user_text: str,
        current_shift: Optional[str] = None,
        response_language: str = "hinglish",
    ) -> Optional[dict[str, Any]]:
        """Query local/Firestore collections for Varanasi hospitals, beds, doctors, HBP 2.2, or ABHA."""
        lowered = (user_text or "").lower()
        shift = current_shift or self.orchestrator.agent2.get_current_ist_shift()

        # 1. ABHA / Beneficiary lookup
        abha_match = re.search(r"\b(\d{14}|SYN_BEN_\d+)\b", user_text or "")
        if abha_match or "wallet" in lowered or "balance" in lowered:
            ident = abha_match.group(1) if abha_match else "SYN_BEN_001"
            ben = await self.firestore.get_beneficiary(ident)
            if ben:
                bal = ben.get("active_pmjay_entitlement_balance_inr", 500000)
                status = ben.get("wallet_status", "active")
                masked = mask_abha(ben.get("abha_number", ""))
                ans = (
                    f"PM-JAY beneficiary {masked} has wallet status '{status}' and available cover balance INR {bal:,}."
                    if response_language == "en"
                    else f"PM-JAY beneficiary {masked} ka wallet status '{status}' hai aur "
                    f"available cover balance INR {bal:,} hai."
                )
                return {
                    "answer_hindi": ans,
                    "facts": {"beneficiary_masked": masked, "wallet_status": status, "balance_inr": bal},
                    "sources": [{"title": "Firestore PM-JAY Beneficiaries", "url": "", "source": "Firestore DB"}],
                }

        # 2. Specific hospital lookup (BHU, Heritage, Apex, DDU, Popular, Kabir Chaura, etc.)
        hospitals = await self.firestore.query_hospitals_by_specialty("ER", active_only=False)
        # Also pull all hospitals via local store or broad query
        all_hosps: dict[str, dict[str, Any]] = {}
        for code in ("ER", "MC", "SG", "MG"):
            for h in await self.firestore.query_hospitals_by_specialty(code, active_only=False):
                all_hosps[h["hospital_id"]] = h

        matched_hosp = None
        hospital_aliases = {
            "bhu": "HOSP9G13786",
            "sunderlal": "HOSP9G13786",
            "apex": "HOSP_UP_VNS_009",
            "heritage": "HOSP_UP_VNS_010",
            "popular": "HOSP_UP_VNS_011",
            "ddu": "HOSP_UP_VNS_001",
            "deen dayal": "HOSP_UP_VNS_001",
            "kabir": "HOSP_UP_VNS_002",
            "laxmi": "HOSP_UP_VNS_012",
        }
        for alias, hid in hospital_aliases.items():
            if alias in lowered and hid in all_hosps:
                matched_hosp = all_hosps[hid]
                break
        if matched_hosp is None:
            for h in all_hosps.values():
                name_tokens = [
                    t.strip("(),.")
                    for t in h["hospital_name"].lower().split()
                    if len(t.strip("(),.")) > 4 and t.strip("(),.") not in GENERIC_HOSPITAL_NAME_TOKENS
                ]
                if any(re.search(rf"\b{re.escape(tok)}\b", lowered) for tok in name_tokens):
                    matched_hosp = h
                    break

        if matched_hosp is not None:
            hid = matched_hosp["hospital_id"]
            tel = await self.firestore.get_bed_telemetry(hid) or {}
            icu = tel.get("icu_ventilator_beds", {}).get("available", 0)
            cas = tel.get("casualty_triage_beds", {}).get("available", 0)
            hdu = tel.get("hdu_oxygen_beds", {}).get("available", 0)
            phone = matched_hosp.get("contact", {}).get("casualty_desk_phone", "N/A")
            is_24 = matched_hosp.get("emergency_24x7", True)
            specs = ", ".join(matched_hosp.get("specialty_labels", [])[:6])
            if response_language == "en":
                open_txt = "open 24x7" if is_24 else "daytime hours"
                ans = (
                    f"{matched_hosp['hospital_name']} ({open_txt}, Ayushman PM-JAY empanelled) currently has "
                    f"{icu} ICU ventilator beds, {hdu} HDU oxygen beds, and {cas} casualty beds available. "
                    f"Specialties: {specs}. Casualty desk phone: {phone}."
                )
            else:
                open_txt = "24x7 open" if is_24 else "day timings"
                ans = (
                    f"{matched_hosp['hospital_name']} ({open_txt}, Ayushman PM-JAY empanelled) mein abhi "
                    f"{icu} ICU ventilator beds, {hdu} HDU oxygen beds, aur {cas} casualty beds khali hain. "
                    f"Specialties: {specs}. Casualty desk phone: {phone}."
                )
            return {
                "answer_hindi": ans,
                "facts": {
                    "hospital_id": hid,
                    "hospital_name": matched_hosp["hospital_name"],
                    "icu_beds_free": icu,
                    "casualty_beds_free": cas,
                    "phone": phone,
                },
                "sources": [{"title": f"Firestore Hospital Registry ({hid})", "url": "", "source": "Firestore DB"}],
            }

        # 3. Hospital list / beds overview in Varanasi
        if any(k in lowered for k in ("hospital", "bed", "अस्पताल", "बेड")) and any(
            k in lowered for k in ("list", "how many", "kitne", "which", "all", "varanasi", "covered")
        ):
            top_list = sorted(all_hosps.values(), key=lambda x: x.get("tier_rating", 0), reverse=True)[:5]
            names = "; ".join(f"{h['hospital_name']} ({h.get('locality', 'Varanasi')})" for h in top_list)
            ans = (
                f"There are {len(all_hosps)} active PM-JAY Ayushman hospitals registered in Varanasi. Top facilities: {names}."
                if response_language == "en"
                else f"Varanasi mein {len(all_hosps)} active PM-JAY Ayushman hospitals registered hain. Top facilities: {names}."
            )
            return {
                "answer_hindi": ans,
                "facts": {"total_hospitals": len(all_hosps), "sample": [h["hospital_name"] for h in top_list]},
                "sources": [{"title": "Firestore Varanasi PM-JAY Registry", "url": "", "source": "Firestore DB"}],
            }

        # 4. HBP 2.2 specialties / coverage questions
        packages = await self.firestore.list_hbp_packages()
        for pkg in packages:
            sp_name = pkg.get("specialty_name", "").lower()
            if sp_name and any(tok in lowered for tok in sp_name.split() if len(tok) > 4):
                rule = pkg.get("emergency_preauth_rule", "mandatory")
                auto_hr = pkg.get("deemed_auto_approval_hours", 6)
                return {
                    "answer_hindi": (
                        f"Haan, PM-JAY HBP 2.2 ke tahat '{pkg['specialty_name']}' ({pkg['specialty_code']}) "
                        f"covered hai. Emergency pre-auth rule: {rule} "
                        f"(deemed auto-approval window: {auto_hr} hours). "
                        f"Notes: {pkg.get('preauth_notes', '')}"
                    ),
                    "facts": {
                        "specialty_code": pkg["specialty_code"],
                        "specialty_name": pkg["specialty_name"],
                        "preauth_rule": rule,
                    },
                    "sources": [{"title": f"PM-JAY HBP 2.2 ({pkg['specialty_code']})", "url": "", "source": "Firestore DB"}],
                }

        if any(k in lowered for k in ("specialt", "hbp", "package", "covered")):
            sample_names = ", ".join(p["specialty_name"] for p in packages[:8])
            return {
                "answer_hindi": (
                    f"PM-JAY HBP 2.2 database mein {len(packages)} clinical specialties covered hain, "
                    f"jinmein {sample_names} aadi shamil hain. Kisi specific bimari ya hospital ke baare mein pooch sakte hain."
                ),
                "facts": {"total_specialties": len(packages)},
                "sources": [{"title": "Firestore PM-JAY HBP 2.2 Taxonomy", "url": "", "source": "Firestore DB"}],
            }

        return None

    async def handle_turn(
        self,
        session_id: str,
        user_text: str,
        history: list[dict[str, str]],
        origin_landmark: str = "Varanasi_Cantt_Station",
        caller_phone: str = "+91-9000010001",
        user_confirmed_outbound: bool = False,
        abha_or_beneficiary_id: Optional[str] = None,
        prior_specialty_code: Optional[str] = None,
        current_shift: Optional[str] = None,
        simulated_desk_outcomes: Optional[dict[str, str]] = None,
        caller_coordinates: Optional[dict[str, float]] = None,
        preferred_language: Optional[str] = None,
        location_required: bool = False,
        selected_hospital_id: Optional[str] = None,
        selected_hospital_doc: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Intelligently decide how to respond to the caller's turn in English or Hinglish."""
        cleaned = (user_text or "").strip()
        lowered = cleaned.lower()
        cleaned_no_punct = re.sub(r"[।,.!?]+", "", lowered).strip()
        lang = detect_user_language(cleaned, preferred_language=preferred_language)

        # 0. Explicit confirmation click / caller override goes straight to triage orchestrator
        if user_confirmed_outbound:
            return await self.orchestrator.run_triage(
                session_id=session_id,
                transcript=cleaned,
                origin_landmark=origin_landmark,
                caller_phone=caller_phone,
                user_confirmed_outbound=True,
                abha_or_beneficiary_id=abha_or_beneficiary_id,
                prior_specialty_code=prior_specialty_code,
                current_shift=current_shift,
                simulated_desk_outcomes=simulated_desk_outcomes,
                caller_coordinates=caller_coordinates,
                preferred_language=lang,
                location_required=location_required,
                selected_hospital_id=selected_hospital_id,
                selected_hospital_doc=selected_hospital_doc,
            )

        # 1. Greeting check with non-repeating conversational memory
        if cleaned_no_punct in NON_CLINICAL_GREETINGS:
            prior_greetings = sum(
                1 for m in history if m.get("role") == "user" and m.get("text", "").strip().lower() in NON_CLINICAL_GREETINGS
            )
            if lang == "en":
                reply = (
                    "Hello! I am AyushSync, your Varanasi Ayushman Bharat (PM-JAY) emergency and healthcare assistant. "
                    "I can help you find the nearest open 24x7 PM-JAY hospital and on-duty doctor, verify availability by phone to reserve an emergency bed, "
                    "escalate urgent trauma to 108 ambulance, or answer healthcare and PM-JAY questions. How can I help you today?"
                    if prior_greetings == 0
                    else "Please go ahead! Is someone experiencing a medical emergency, or would you like to check a Varanasi Ayushman hospital, doctor, or PM-JAY rule?"
                )
            else:
                reply = (
                    "Namaste! Main AyushSync hoon — aapka Varanasi Ayushman Bharat (PM-JAY) emergency aur healthcare sahayak. "
                    "Main aapke liye nearest open 24x7 PM-JAY hospital aur on-duty doctor dhundh sakta hoon, hospital desk par call karke bed reserve kar sakta hoon, "
                    "gambhir sthiti mein 108 ambulance madad dila sakta hoon, aur PM-JAY ya medical sawaalon ka jawab de sakta hoon. Batayein aaj main aapki kaise madad karoon?"
                    if prior_greetings == 0
                    else "Ji batayein! Kya kisi ko abhi medical emergency hai, ya aap Varanasi ke kisi "
                    "Ayushman hospital, doctor, ya PM-JAY card ke baare mein jaankari chahte hain?"
                )
            reply = await self._polish_reply_with_vertex(
                "CONVERSATIONAL_GREETING",
                cleaned,
                history,
                {
                    "role": "greeting",
                    "city": "Varanasi",
                    "scheme": "Ayushman Bharat PM-JAY",
                    "capabilities": [
                        "Find nearest open 24x7 Varanasi PM-JAY hospital and on-duty specialist",
                        "Call the hospital casualty desk to verify availability and reserve a PM-JAY bed",
                        "Escalate life-threatening trauma to National 108 ambulance",
                        "Answer PM-JAY rules, hospital, doctor, and general healthcare questions",
                    ],
                },
                reply,
                lang,
            )
            return {
                "session_id": session_id,
                "current_state": "CONVERSATIONAL_REPLY",
                "state_trace": ["CONVERSATIONAL_REPLY"],
                "ranked_hospitals": [],
                "response_language": lang,
                "final_voice_response_hindi": reply,
            }

        # 2. Out-of-scope refusal
        if self._is_out_of_scope(cleaned):
            msg = (
                "I can't provide information on that. I can only assist with healthcare, medical emergencies, Varanasi hospitals, and Ayushman Bharat (PM-JAY)."
                if lang == "en"
                else "I can't provide information on that. Main sirf healthcare, medical emergencies, Varanasi hospitals, aur Ayushman Bharat (PM-JAY) se jude sawaalon ka jawab de sakta hoon."
            )
            return {
                "session_id": session_id,
                "current_state": "OUT_OF_SCOPE",
                "state_trace": ["OUT_OF_SCOPE"],
                "ranked_hospitals": [],
                "response_language": lang,
                "final_voice_response_hindi": msg,
            }

        # 3. Nearby / Currently Open Hospital Check (uses Live GPS when available)
        if self._is_nearby_open_hospital_query(cleaned):
            return await self._answer_nearby_open_hospitals(
                session_id=session_id,
                user_text=cleaned,
                origin_landmark=origin_landmark,
                current_shift=current_shift,
                caller_coordinates=caller_coordinates,
                response_language=lang,
            )

        # 3.2 Talk to caller first to discover patient issue before choosing/calling a hospital
        if self._is_vague_assistance_request(cleaned):
            prior_clarify = sum(
                1
                for m in history
                if m.get("role") == "assistant"
                and ("mukhya takleef" in m.get("text", "").lower() or "symptoms" in m.get("text", "").lower())
            )
            if lang == "en":
                clarify_reply = (
                    "I am ready to help. Please tell me what symptoms or medical problem the patient has "
                    "(such as chest pain, high fever, breathing difficulty, injury, or dizziness). "
                    "Once I know the issue, I will check the nearest open hospital, doctor on duty, and bed availability."
                    if prior_clarify == 0
                    else "Please share the patient's main symptom (e.g., pain location, fever, breathing issue, or injury) so I can immediately match the right specialist and open Ayushman hospital."
                )
            else:
                clarify_reply = (
                    "Main aapki madad ke liye taiyaar hoon. Kripya batayein patient ko abhi kya mukhya takleef ya symptoms hain "
                    "(jaise sine mein dard, tez bukhar, saans ki dikkat, chot/accident, ya chakkar)? "
                    "Aap apna area aur ABHA/Ayushman card bhi bata sakte hain — uske baad main open hospital, doctor aur bed check karke call karunga."
                    if prior_clarify == 0
                    else "Kripya bas patient ke main symptoms batayein (jaise dard, bukhar, saans ya chot kis jagah aur kitni severe hai), taki main turant sahi specialist aur khula Ayushman hospital check kar sakoon."
                )
            clarify_reply = await self._polish_reply_with_vertex(
                "CLARIFY_SYMPTOMS",
                cleaned,
                history,
                {"ask_for": ["symptoms", "location_or_area", "abha_card_optional"]},
                clarify_reply,
                lang,
            )
            return {
                "session_id": session_id,
                "current_state": "CLARIFY_SYMPTOMS",
                "state_trace": ["CLARIFY_SYMPTOMS"],
                "ranked_hospitals": [],
                "response_language": lang,
                "final_voice_response_hindi": clarify_reply,
            }

        # 3.5 Optional LLM intent & response check (when funded LLM key is configured)
        llm_plan = await self._try_llm_json(
            cleaned,
            history,
            system_instruction=(
                "You are AyushSync, an intelligent Varanasi PM-JAY emergency & healthcare assistant. "
                "Decide intent: 'EMERGENCY_TRIAGE' (patient symptoms/accident/need hospital or 108), "
                "'DB_QUERY' (asking about Varanasi hospitals, beds, doctors, HBP 2.2 packages), "
                "'WEB_SEARCH' (general healthcare/Ayushman Bharat question needing internet lookup), "
                "or 'OUT_OF_SCOPE' (unrelated to healthcare/hospitals/PM-JAY). "
                'Return JSON: {"intent": "...", "search_query": "...", "direct_reply_hindi": "..."}.'
            ),
        )
        if llm_plan:
            intent = llm_plan.get("intent", "")
            if intent == "OUT_OF_SCOPE":
                return {
                    "session_id": session_id,
                    "current_state": "OUT_OF_SCOPE",
                    "state_trace": ["OUT_OF_SCOPE"],
                    "ranked_hospitals": [],
                    "final_voice_response_hindi": llm_plan.get("direct_reply_hindi")
                    or "I can't provide information on that. Yeh sawaal mere healthcare aur PM-JAY scope se bahar hai.",
                }
            if intent == "EMERGENCY_TRIAGE":
                return await self.orchestrator.run_triage(
                    session_id=session_id,
                    transcript=cleaned,
                    origin_landmark=origin_landmark,
                    caller_phone=caller_phone,
                    user_confirmed_outbound=False,
                    abha_or_beneficiary_id=abha_or_beneficiary_id,
                    prior_specialty_code=prior_specialty_code,
                    current_shift=current_shift,
                    simulated_desk_outcomes=simulated_desk_outcomes,
                    caller_coordinates=caller_coordinates,
                    preferred_language=lang,
                    location_required=location_required,
                    selected_hospital_id=selected_hospital_id,
                    selected_hospital_doc=selected_hospital_doc,
                )

        # 4. Grounded Database QA (before internet search!)
        if self._is_db_query(cleaned) or (llm_plan and llm_plan.get("intent") == "DB_QUERY"):
            db_ans = await self._answer_from_database(
                cleaned, current_shift=current_shift, response_language=lang
            )
            if db_ans is not None:
                voiced = await self._polish_reply_with_vertex(
                    "DB_ANSWER",
                    cleaned,
                    history,
                    db_ans["facts"],
                    db_ans["answer_hindi"],
                    lang,
                )
                return {
                    "session_id": session_id,
                    "current_state": "KNOWLEDGE_ANSWER",
                    "state_trace": ["KNOWLEDGE_ANSWER"],
                    "ranked_hospitals": [],
                    "knowledge_sources": db_ans["sources"],
                    "knowledge_facts": db_ans["facts"],
                    "response_language": lang,
                    "final_voice_response_hindi": voiced,
                }

        # 5. Emergency Triage Pipeline (symptoms, trauma, 108, nearest hospital)
        if self._is_emergency_triage(cleaned, prior_specialty_code):
            return await self.orchestrator.run_triage(
                session_id=session_id,
                transcript=cleaned,
                origin_landmark=origin_landmark,
                caller_phone=caller_phone,
                user_confirmed_outbound=False,
                abha_or_beneficiary_id=abha_or_beneficiary_id,
                prior_specialty_code=prior_specialty_code,
                current_shift=current_shift,
                simulated_desk_outcomes=simulated_desk_outcomes,
                caller_coordinates=caller_coordinates,
                preferred_language=lang,
                location_required=location_required,
                selected_hospital_id=selected_hospital_id,
                selected_hospital_doc=selected_hospital_doc,
            )

        # 6. Check DB first even if phrasing wasn't a standard trigger, then Live Internet Search
        db_ans = await self._answer_from_database(
            cleaned, current_shift=current_shift, response_language=lang
        )
        if db_ans is not None:
            return {
                "session_id": session_id,
                "current_state": "KNOWLEDGE_ANSWER",
                "state_trace": ["KNOWLEDGE_ANSWER"],
                "ranked_hospitals": [],
                "knowledge_sources": db_ans["sources"],
                "knowledge_facts": db_ans["facts"],
                "response_language": lang,
                "final_voice_response_hindi": db_ans["answer_hindi"],
            }

        is_healthcare_topic = (
            any(k in lowered for k in HEALTHCARE_OR_PMJAY_KEYWORDS)
            or (llm_plan is not None and llm_plan.get("intent") == "WEB_SEARCH")
        )
        if is_healthcare_topic:
            search_q = (llm_plan or {}).get("search_query") or cleaned
            hits: list[WebSearchHit] = await self.web_search.search(search_q, max_results=3)
            if hits:
                # Optionally ask funded LLM to synthesize hits concisely
                summary_text = None
                if not self._gemini_disabled:
                    snippets_blob = "\n".join(f"- {h.title}: {h.snippet}" for h in hits)
                    synth = await self._try_llm_json(
                        f"Question: {cleaned}\nWeb search snippets:\n{snippets_blob}",
                        history,
                        system_instruction=(
                            "Synthesize a clear, accurate 2-3 sentence answer in Hinglish/English using ONLY the "
                            'provided web search snippets. Return JSON: {"answer": "..."}.'
                        ),
                    )
                    if synth and synth.get("answer"):
                        summary_text = synth["answer"]

                if not summary_text:
                    summary_text = f"{hits[0].title}: {hits[0].snippet}"
                    if len(hits) > 1 and hits[1].snippet:
                        summary_text += f" | More: {hits[1].snippet[:180]}"

                return {
                    "session_id": session_id,
                    "current_state": "WEB_SEARCH_ANSWER",
                    "state_trace": ["WEB_SEARCH_ANSWER"],
                    "ranked_hospitals": [],
                    "knowledge_sources": [
                        {"title": h.title, "snippet": h.snippet, "url": h.url, "source": h.source}
                        for h in hits
                    ],
                    "final_voice_response_hindi": summary_text,
                }
            return {
                "session_id": session_id,
                "current_state": "WEB_SEARCH_ANSWER",
                "state_trace": ["WEB_SEARCH_ANSWER"],
                "ranked_hospitals": [],
                "knowledge_sources": [],
                "final_voice_response_hindi": (
                    "Yeh jaankari mere local PM-JAY database mein nahi hai aur abhi live web search se "
                    "verified result nahi mil paaya. Kripya apna sawaal thoda aur specific poochein ya "
                    "14555 (PM-JAY helpline) par check karein."
                ),
            }

        # 7. Unclear / non-healthcare fallback -> refuse cleanly instead of looping DDU Hospital
        return {
            "session_id": session_id,
            "current_state": "OUT_OF_SCOPE",
            "state_trace": ["OUT_OF_SCOPE"],
            "ranked_hospitals": [],
            "final_voice_response_hindi": (
                "I can't provide an answer for that. Main sirf medical emergencies, Varanasi Ayushman "
                "hospitals, aur PM-JAY healthcare sawaalon mein madad kar sakta hoon. Agar koi emergency hai "
                "toh symptoms batayein, ya hospital/PM-JAY se juda sawaal poochein."
            ),
        }

    async def _answer_nearby_open_hospitals(
        self,
        session_id: str,
        user_text: str,
        origin_landmark: str,
        current_shift: Optional[str],
        caller_coordinates: Optional[dict[str, float]],
        response_language: str = "hinglish",
    ) -> dict[str, Any]:
        """Return currently-open hospitals ranked by live GPS distance or selected zone."""
        lowered = (user_text or "").lower()
        asks_about_self = any(w in lowered for w in ("to me", "near me", "around me", "mere paas"))
        explicit_landmark = any(re.search(p, lowered) for p, _ in LANDMARK_PATTERNS)

        if explicit_landmark and not asks_about_self:
            effective_landmark = Agent1Triage.extract_origin_landmark(user_text, origin_landmark)
            effective_coords = None
        else:
            effective_landmark = origin_landmark
            effective_coords = caller_coordinates

        res = await self.nearby_hospitals.find_nearby_open_hospitals(
            origin_landmark=effective_landmark,
            caller_coordinates=effective_coords,
            current_shift=current_shift,
            top_k=3,
        )
        hospitals = res.get("hospitals", [])
        used_gps = bool(res.get("used_live_gps"))
        checked_time = res.get("checked_time_ist", "")
        mode = res.get("mode", "varanasi_firestore")

        if not hospitals and effective_coords is not None:
            lat = effective_coords["latitude"]
            lon = effective_coords["longitude"]
            hits = await self.web_search.search(f"open hospital 24x7 near {lat:.2f} {lon:.2f}", max_results=3)
            if hits:
                return {
                    "session_id": session_id,
                    "current_state": "WEB_SEARCH_ANSWER",
                    "state_trace": ["WEB_SEARCH_ANSWER"],
                    "ranked_hospitals": [],
                    "knowledge_sources": [
                        {"title": h.title, "snippet": h.snippet, "url": h.url, "source": h.source}
                        for h in hits
                    ],
                    "final_voice_response_hindi": f"{hits[0].title}: {hits[0].snippet}",
                }

        loc_note_en = "near your live GPS location" if used_gps else f"near {effective_landmark.replace('_', ' ')}"
        loc_note_hi = "aapki live GPS location ke paas" if used_gps else f"{effective_landmark.replace('_', ' ')} ke paas"
        summary_items = [
            (
                f"#{h['rank']} {h['hospital_name']} ({h['open_status_label']}, "
                f"{h['distance_km']} km / ~{h['eta_minutes']} min, Phone: {h['casualty_desk_phone']})"
            )
            for h in hospitals[:3]
        ]

        if mode == "osm_live":
            reply = (
                f"Open hospitals currently found {loc_note_en} at {checked_time} (OpenStreetMap live data): "
                + "; ".join(summary_items)
                + ". Please verify PM-JAY card acceptance and bed availability at the hospital desk before arrival."
                if response_language == "en"
                else f"Abhi ({checked_time}) {loc_note_hi} (OpenStreetMap live data) yeh hospitals khule mile: "
                + "; ".join(summary_items)
                + ". Kripya pahunchne se pehle PM-JAY card aur bed availability desk par verify kar lein."
            )
            sources = [
                {
                    "title": f"{h['hospital_name']} — Google Maps Route ({h['open_status_label']})",
                    "url": h.get("google_maps_url", ""),
                    "source": "OpenStreetMap Overpass Live",
                }
                for h in hospitals[:3]
            ]
        else:
            if response_language == "en":
                gps_tip = "" if used_gps else " (Tip: Tap 'Use Live GPS' for exact distance from your current location.)"
                reply = (
                    f"Right now ({checked_time}), these open Ayushman PM-JAY hospitals are closest {loc_note_en}: "
                    + "; ".join(summary_items)
                    + f". If this is an emergency, tell me the patient's symptoms so I can check the on-duty doctor and call to reserve a bed.{gps_tip}"
                )
            else:
                gps_tip = "" if used_gps else " (Tip: Apni exact location ke liye 'Use Live GPS' button dabayein.)"
                reply = (
                    f"Abhi ({checked_time}) {loc_note_hi} yeh Ayushman PM-JAY open hospitals sabse nazdeek hain: "
                    + "; ".join(summary_items)
                    + f". Agar emergency hai to patient ke symptoms batayein, main doctor aur bed confirm karne ke liye call karunga.{gps_tip}"
                )
            sources = [
                {
                    "title": f"{h['hospital_name']} — Directions ({h['open_status_label']})",
                    "url": h.get("google_maps_url", ""),
                    "source": "Firestore PM-JAY Registry",
                }
                for h in hospitals[:3]
            ]

        return {
            "session_id": session_id,
            "current_state": "KNOWLEDGE_ANSWER",
            "state_trace": ["KNOWLEDGE_ANSWER"],
            "origin_landmark": effective_landmark,
            "ranked_hospitals": hospitals,
            "knowledge_sources": sources,
            "knowledge_facts": {
                "used_live_gps": used_gps,
                "checked_time_ist": checked_time,
                "mode": mode,
                "open_hospitals_count": len(hospitals),
            },
            "response_language": response_language,
            "final_voice_response_hindi": reply,
        }

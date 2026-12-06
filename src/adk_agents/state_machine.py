"""Multi-Agent State Machine Orchestrator using LangGraph & Google Cloud ADK contracts.

State sequence:
  CALL_START -> TRIAGE_EVALUATION
    -> (if CRITICAL 108 trigger) -> EMERGENCY_108_BRIDGE -> END
    -> (else) -> ROSTER_CAPACITY_QUERY -> SPOKEN_CONFIRMATION
      -> (if user_confirmed_outbound) -> OUTBOUND_VERIFICATION
        -> (if verified) -> HANDOVER_PREAUTH -> END
        -> (if all 3 fail) -> DISTRICT_CONTROL_ROOM -> END
      -> (if awaiting confirmation) -> END (returns verbal read-back prompt)
"""

from __future__ import annotations

import operator
from dataclasses import asdict
from typing import Annotated, Any, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from src.adk_agents.agent1_triage import Agent1Triage, TriageAssessment
from src.adk_agents.agent2_roster_matcher import Agent2RosterMatcher, RadiusDiscoveryResult, RankedHospital
from src.adk_agents.agent3_outbound_desk import Agent3OutboundDesk, DeskVerificationResult
from src.adk_agents.agent4_preauth_handover import Agent4PreAuthHandover, PreAuthHandoverResult
from src.adk_agents.emergency_bridge import Emergency108Bridge, EmergencyEscalationResult
from src.services.firestore_service import FirestoreService
from src.services.language_utils import detect_user_language
from src.services.messaging_service import MessagingService
from src.services.vertex_search_service import VertexSearchService


class TriagePipelineState(TypedDict, total=False):
    session_id: str
    transcript: str
    origin_landmark: str
    caller_phone: str
    abha_or_beneficiary_id: Optional[str]
    prior_specialty_code: Optional[str]
    current_shift: Optional[str]
    caller_coordinates: Optional[dict[str, float]]
    user_confirmed_outbound: bool
    location_required: bool
    selected_hospital_id: Optional[str]
    selected_hospital_doc: Optional[dict[str, Any]]
    simulated_desk_outcomes: Optional[dict[str, str]]
    response_language: str

    # Runtime state transitions
    current_state: str
    state_trace: Annotated[list[str], operator.add]
    triage_assessment: dict[str, Any]
    ranked_hospitals: list[dict[str, Any]]
    hospital_options_under_10km: dict[str, Any]
    readback_prompt_hindi: str
    desk_verification: dict[str, Any]
    preauth_handover: dict[str, Any]
    emergency_escalation: dict[str, Any]
    district_escalation: dict[str, Any]
    final_voice_response_hindi: str

    # Internal object references for fast handoff between nodes
    _assessment_obj: TriageAssessment
    _ranked_objs: list[RankedHospital]
    _radius_obj: RadiusDiscoveryResult
    _desk_obj: DeskVerificationResult


class AyushSyncOrchestrator:
    """Coordinates the 4-Agent ADK pipeline via a deterministic LangGraph state machine."""

    def __init__(
        self,
        firestore_service: Optional[FirestoreService] = None,
        vertex_search_service: Optional[VertexSearchService] = None,
        messaging_service: Optional[MessagingService] = None,
        desk_timeout_seconds: float = 25.0,
    ) -> None:
        self.firestore = firestore_service or FirestoreService()
        self.vertex_search = vertex_search_service or VertexSearchService(self.firestore)
        self.messaging = messaging_service or MessagingService()

        self.agent1 = Agent1Triage(self.vertex_search)
        self.agent2 = Agent2RosterMatcher(self.firestore)
        self.agent3 = Agent3OutboundDesk(
            self.firestore, self.messaging, timeout_seconds=desk_timeout_seconds
        )
        self.agent4 = Agent4PreAuthHandover(self.firestore, self.messaging)
        self.emergency_bridge = Emergency108Bridge(self.firestore)

        self._graph = self._build_graph()

    def _build_graph(self) -> Any:
        builder = StateGraph(TriagePipelineState)

        builder.add_node("triage_evaluation", self._node_triage_evaluation)
        builder.add_node("clarify_symptoms", self._node_clarify_symptoms)
        builder.add_node("require_location", self._node_require_location)
        builder.add_node("emergency_108_bridge", self._node_emergency_108_bridge)
        builder.add_node("roster_capacity_query", self._node_roster_capacity_query)
        builder.add_node("spoken_confirmation", self._node_spoken_confirmation)
        builder.add_node("outbound_verification", self._node_outbound_verification)
        builder.add_node("handover_preauth", self._node_handover_preauth)
        builder.add_node("district_control_room", self._node_district_control_room)

        builder.add_edge(START, "triage_evaluation")
        builder.add_conditional_edges(
            "triage_evaluation",
            self._route_after_triage,
            {
                "clarify_symptoms": "clarify_symptoms",
                "require_location": "require_location",
                "emergency_108_bridge": "emergency_108_bridge",
                "roster_capacity_query": "roster_capacity_query",
            },
        )
        builder.add_edge("clarify_symptoms", END)
        builder.add_edge("require_location", END)
        builder.add_edge("emergency_108_bridge", END)
        builder.add_edge("roster_capacity_query", "spoken_confirmation")
        builder.add_conditional_edges(
            "spoken_confirmation",
            self._route_after_confirmation,
            {
                "outbound_verification": "outbound_verification",
                "await_user_consent": END,
            },
        )
        builder.add_conditional_edges(
            "outbound_verification",
            self._route_after_desk,
            {
                "handover_preauth": "handover_preauth",
                "district_control_room": "district_control_room",
            },
        )
        builder.add_edge("handover_preauth", END)
        builder.add_edge("district_control_room", END)
        return builder.compile()

    async def _node_triage_evaluation(self, state: TriagePipelineState) -> dict[str, Any]:
        assessment = await self.agent1.assess(
            transcript=state["transcript"],
            default_origin=state.get("origin_landmark", "Varanasi_Cantt_Station"),
            prior_specialty_code=state.get("prior_specialty_code"),
        )
        return {
            "current_state": "TRIAGE_EVALUATION",
            "state_trace": ["CALL_START", "TRIAGE_EVALUATION"],
            "origin_landmark": assessment.origin_landmark,
            "_assessment_obj": assessment,
            "triage_assessment": {
                "specialty_code": assessment.specialty_code,
                "specialty_name": assessment.specialty_name,
                "confidence": assessment.confidence,
                "severity": assessment.severity.value,
                "requires_icu": assessment.requires_icu,
                "required_bed_type": assessment.required_bed_type,
                "escalate_108_immediately": assessment.escalate_108_immediately,
                "escalation_urgency_level": assessment.escalation_urgency_level,
                "extracted_abha_number": assessment.extracted_abha_number,
                "origin_landmark": assessment.origin_landmark,
                "is_barge_in_override": assessment.is_barge_in_override,
                "ambiguity_fallback": assessment.ambiguity_fallback,
                "needs_clarification": assessment.needs_clarification,
                "condition_summary": assessment.condition_summary,
            },
        }

    @staticmethod
    def _route_after_triage(state: TriagePipelineState) -> str:
        assessment = state["_assessment_obj"]
        if assessment.needs_clarification:
            return "clarify_symptoms"
        has_gps = (
            state.get("caller_coordinates") is not None
            and "latitude" in (state.get("caller_coordinates") or {})
            and "longitude" in (state.get("caller_coordinates") or {})
        )
        if state.get("location_required") and not has_gps and not assessment.origin_landmark:
            return "require_location"
        if assessment.escalate_108_immediately:
            return "emergency_108_bridge"
        return "roster_capacity_query"

    async def _node_require_location(self, state: TriagePipelineState) -> dict[str, Any]:
        assessment = state["_assessment_obj"]
        lang = state.get("response_language", "hinglish")
        issue_desc = assessment.specialty_name or "Emergency Triage"
        prompt = (
            f"I understand the patient's issue ({issue_desc}). Your current location is required to find all Ayushman Bharat and nearby non-Ayushman hospitals within 10 km. "
            "Please select your Varanasi area, say your locality/landmark, or tap Use Live GPS."
            if lang == "en"
            else f"Mujhe patient ki samasya ({issue_desc}) samajh aa gayi hai. 10 km ke andar sabhi Ayushman Bharat aur nazdeeki hospitals check karne ke liye aapki location zaroori hai. "
            "Kripya apna Varanasi area select karein, bolein (jaise Cantt, Lanka BHU, Godowlia, Sigra), ya Use Live GPS dabayein."
        )
        return {
            "current_state": "REQUIRE_LOCATION",
            "state_trace": ["REQUIRE_LOCATION"],
            "ranked_hospitals": [],
            "hospital_options_under_10km": {},
            "response_language": lang,
            "final_voice_response_hindi": prompt,
        }

    async def _node_clarify_symptoms(self, state: TriagePipelineState) -> dict[str, Any]:
        lang = state.get("response_language", "hinglish")
        prompt = (
            "Hello! I am AyushSync, your PM-JAY emergency assistant. "
            "Please tell me what symptoms or medical emergency the patient is experiencing "
            "(such as chest pain, fever, breathing difficulty, or an injury), "
            "so I can check the nearest open hospital and on-duty doctor."
            if lang == "en"
            else "Namaste! Main AyushSync PM-JAY emergency sahayak hoon. "
            "Kripya batayein patient ko kya takleef ya emergency hai "
            "(jaise sine mein dard, chot, bukhar, ya saans ki dikkat), "
            "taki main aapke paas ka sahi Ayushman hospital aur on-duty doctor check kar sakoon."
        )
        return {
            "current_state": "CLARIFY_SYMPTOMS",
            "state_trace": ["CLARIFY_SYMPTOMS"],
            "ranked_hospitals": [],
            "response_language": lang,
            "final_voice_response_hindi": prompt,
        }

    async def _node_emergency_108_bridge(self, state: TriagePipelineState) -> dict[str, Any]:
        assessment = state["_assessment_obj"]
        lang = state.get("response_language", "hinglish")
        esc: EmergencyEscalationResult = await self.emergency_bridge.escalate(
            caller_phone=state.get("caller_phone", "+91-9000010001"),
            current_location_landmark=assessment.origin_landmark,
            clinical_distress_summary=assessment.transcript,
            triage_urgency_level=assessment.escalation_urgency_level or "CRITICAL_TRAUMA",
            coordinates=state.get("caller_coordinates"),
            response_language=lang,
        )
        return {
            "current_state": "EMERGENCY_108_BRIDGE",
            "state_trace": ["EMERGENCY_108_BRIDGE"],
            "emergency_escalation": asdict(esc),
            "response_language": lang,
            "final_voice_response_hindi": esc.caller_announcement_hindi,
        }

    @staticmethod
    def _serialize_hospital_option(h: RankedHospital, closer_than_ayushman: bool = False) -> dict[str, Any]:
        return {
            "rank": h.rank,
            "hospital_id": h.hospital_id,
            "hospital_name": h.hospital_name,
            "matched_specialty_code": h.matched_specialty_code,
            "specialist_role": h.specialist_role,
            "shift_window": h.shift_window,
            "casualty_beds_free": h.casualty_beds_free,
            "icu_beds_free": h.icu_beds_free,
            "distance_km": h.distance_km,
            "eta_minutes": h.eta_minutes,
            "rank_score": h.rank_score,
            "casualty_desk_phone": h.casualty_desk_phone,
            "address": h.address,
            "is_open_24x7": h.is_open_24x7,
            "pmjay_empanelled": h.pmjay_empanelled,
            "closer_than_ayushman": closer_than_ayushman,
            "doctor_status": h.doctor_status,
            "shift_window_display": h.shift_window_display,
            "verification_source": h.verification_source,
            "google_maps_url": (h.hospital_doc or {}).get("emergency_gate", {}).get("google_maps_navigation_url", ""),
        }

    async def _node_roster_capacity_query(self, state: TriagePipelineState) -> dict[str, Any]:
        assessment = state["_assessment_obj"]
        lowered_tx = assessment.transcript.lower()
        excluded: set[str] = set()
        if "bhu bahut door" in lowered_tx or "bhu door" in lowered_tx:
            excluded.add("HOSP9G13786")
        eff_coords = None if assessment.has_explicit_landmark_override else state.get("caller_coordinates")
        ranked = await self.agent2.find_top_hospitals(
            specialty_code=assessment.specialty_code,
            origin_landmark=assessment.origin_landmark,
            requires_icu=assessment.requires_icu,
            current_shift=state.get("current_shift"),
            top_k=3,
            prefer_nearest=assessment.is_barge_in_override,
            exclude_hospital_ids=excluded,
            caller_coordinates=eff_coords,
        )
        radius_res = await self.agent2.find_hospitals_within_radius(
            specialty_code=assessment.specialty_code,
            origin_landmark=assessment.origin_landmark,
            requires_icu=assessment.requires_icu,
            current_shift=state.get("current_shift"),
            max_radius_km=10.0,
            exclude_hospital_ids=excluded,
            caller_coordinates=eff_coords,
        )
        closer_ids = {h.hospital_id for h in radius_res.non_ayushman_closer}
        options_10km = {
            "radius_km": radius_res.radius_km,
            "location_label": radius_res.location_label,
            "nearest_ayushman_km": radius_res.nearest_ayushman_km,
            "ayushman_hospitals": [
                self._serialize_hospital_option(h, closer_than_ayushman=False)
                for h in radius_res.ayushman_under_10km
            ],
            "non_ayushman_closer_hospitals": [
                self._serialize_hospital_option(h, closer_than_ayushman=True)
                for h in radius_res.non_ayushman_closer
            ],
            "non_ayushman_hospitals": [
                self._serialize_hospital_option(h, closer_than_ayushman=(h.hospital_id in closer_ids))
                for h in radius_res.non_ayushman_under_10km
            ],
        }
        return {
            "current_state": "ROSTER_CAPACITY_QUERY",
            "state_trace": ["ROSTER_CAPACITY_QUERY"],
            "_ranked_objs": ranked,
            "_radius_obj": radius_res,
            "hospital_options_under_10km": options_10km,
            "ranked_hospitals": [self._serialize_hospital_option(h) for h in ranked],
        }

    async def _node_spoken_confirmation(self, state: TriagePipelineState) -> dict[str, Any]:
        ranked = state.get("_ranked_objs", [])
        radius_res = state.get("_radius_obj")
        assessment = state["_assessment_obj"]
        lang = state.get("response_language", "hinglish")
        has_options = bool(
            radius_res and (radius_res.ayushman_under_10km or radius_res.non_ayushman_under_10km)
        )
        if not ranked and not has_options:
            prompt = (
                "Sorry, no nearby hospital currently shows available ICU bed capacity. "
                "I am immediately connecting you to National 108 and the District CMO control room."
                if lang == "en"
                else "Kshama karein, abhi kisi bhi nazdeeki hospital mein ICU bed available nahi dikh raha. "
                "Main turant 108 aur District CMO control room ko connect kar raha hoon."
            )
        elif radius_res and (radius_res.ayushman_under_10km or radius_res.non_ayushman_under_10km):
            prompt = self.agent3.build_10km_selection_prompt(
                location_label=radius_res.location_label,
                ayushman_hospitals=radius_res.ayushman_under_10km,
                non_ayushman_closer=radius_res.non_ayushman_closer,
                required_bed_type=assessment.required_bed_type,
                response_language=lang,
                non_ayushman_under_10km=radius_res.non_ayushman_under_10km,
            )
        else:
            prompt = self.agent3.build_readback_prompt(
                ranked[0], assessment.required_bed_type, response_language=lang
            )

        return {
            "current_state": "SPOKEN_CONFIRMATION",
            "state_trace": ["SPOKEN_CONFIRMATION"],
            "readback_prompt_hindi": prompt,
            "response_language": lang,
            "final_voice_response_hindi": prompt,
        }

    @staticmethod
    def _route_after_confirmation(state: TriagePipelineState) -> str:
        radius_res = state.get("_radius_obj")
        has_any = bool(
            state.get("_ranked_objs")
            or state.get("selected_hospital_id")
            or (radius_res and (radius_res.ayushman_under_10km or radius_res.non_ayushman_under_10km))
        )
        if state.get("user_confirmed_outbound", False) and has_any:
            return "outbound_verification"
        return "await_user_consent"

    async def _node_outbound_verification(self, state: TriagePipelineState) -> dict[str, Any]:
        assessment = state["_assessment_obj"]
        ranked = list(state.get("_ranked_objs", []))
        radius_res = state.get("_radius_obj")
        lang = state.get("response_language", "hinglish")
        sel_id = state.get("selected_hospital_id")
        target_list = ranked

        if sel_id and radius_res is not None:
            chosen = radius_res.all_candidates_by_id.get(sel_id)
            if chosen is not None:
                if chosen.pmjay_empanelled:
                    target_list = [chosen] + [h for h in ranked if h.hospital_id != sel_id]
                else:
                    # Caller deliberately chose a non-Ayushman nearby hospital -> verify & book it directly
                    target_list = [chosen]

        desk_res = await self.agent3.verify_with_failover(
            ranked_hospitals=target_list,
            chief_complaint=assessment.condition_summary or assessment.specialty_name,
            required_bed_type=assessment.required_bed_type,
            origin_landmark=assessment.origin_landmark,
            simulated_outcomes=state.get("simulated_desk_outcomes"),
            preferred_language=lang,
        )
        return {
            "current_state": "OUTBOUND_VERIFICATION",
            "state_trace": ["OUTBOUND_VERIFICATION"],
            "_desk_obj": desk_res,
            "desk_verification": {
                "verified": desk_res.verified,
                "confirmed_hospital_id": (
                    desk_res.confirmed_hospital.hospital_id
                    if desk_res.confirmed_hospital
                    else None
                ),
                "confirmation_token": desk_res.confirmation_token,
                "total_elapsed_ms": desk_res.total_elapsed_ms,
                "attempts": [asdict(a) for a in desk_res.attempts],
            },
        }

    @staticmethod
    def _route_after_desk(state: TriagePipelineState) -> str:
        desk_res = state["_desk_obj"]
        if desk_res.verified and desk_res.confirmed_hospital is not None:
            return "handover_preauth"
        return "district_control_room"

    async def _node_handover_preauth(self, state: TriagePipelineState) -> dict[str, Any]:
        desk_res = state["_desk_obj"]
        assessment = state["_assessment_obj"]
        assert desk_res.confirmed_hospital is not None
        abha_id = state.get("abha_or_beneficiary_id") or assessment.extracted_abha_number
        lang = state.get("response_language", "hinglish")

        handover: PreAuthHandoverResult = await self.agent4.execute_handover(
            hospital=desk_res.confirmed_hospital,
            desk_confirmation_token=desk_res.confirmation_token,
            required_bed_type=assessment.required_bed_type,
            beneficiary_identifier=abha_id,
            caller_phone=state.get("caller_phone", "+91-9000010001"),
            caller_coordinates=state.get("caller_coordinates"),
            response_language=lang,
        )
        return {
            "current_state": "HANDOVER_PREAUTH",
            "state_trace": ["HANDOVER_PREAUTH"],
            "preauth_handover": {
                "preauth_token": handover.preauth_token,
                "desk_confirmation_token": handover.desk_confirmation_token,
                "hospital_id": handover.hospital_id,
                "hospital_name": handover.hospital_name,
                "pmjay_empanelled": handover.pmjay_empanelled,
                "hospital_phone": handover.hospital_phone,
                "rmo_phone": handover.rmo_phone,
                "hospital_address": handover.hospital_address,
                "bed_reserved": handover.bed_reserved,
                "remaining_beds_of_type": handover.remaining_beds_of_type,
                "abha_masked": handover.abha_masked,
                "wallet_status": handover.wallet_status,
                "dno_override_required": handover.dno_override_required,
                "google_maps_url": handover.google_maps_url,
                "dispatch_status": handover.dispatch_record.status,
                "whatsapp_recipient_masked": handover.whatsapp_recipient_masked,
                "whatsapp_share_url": handover.whatsapp_share_url,
                "whatsapp_message_text": handover.whatsapp_message_text,
            },
            "response_language": lang,
            "final_voice_response_hindi": handover.closing_voice_hindi,
        }

    async def _node_district_control_room(self, state: TriagePipelineState) -> dict[str, Any]:
        cmo = await self.firestore.get_escalation_node("ESC_CMO_VNS") or {}
        assessment = state["_assessment_obj"]
        lang = state.get("response_language", "hinglish")
        esc = await self.emergency_bridge.escalate(
            caller_phone=state.get("caller_phone", "+91-9000010001"),
            current_location_landmark=assessment.origin_landmark,
            clinical_distress_summary=assessment.transcript,
            triage_urgency_level="CRITICAL_TRAUMA",
            response_language=lang,
        )
        return {
            "current_state": "DISTRICT_CONTROL_ROOM",
            "state_trace": ["DISTRICT_CONTROL_ROOM"],
            "district_escalation": {
                "cmo_node": cmo,
                "emergency_108_backup": asdict(esc),
            },
            "response_language": lang,
            "final_voice_response_hindi": (
                "All three top hospitals are currently busy or at full capacity. "
                "I am immediately connecting you to the Varanasi District CMO control room and National 108 ambulance backup."
                if lang == "en"
                else "Teeno hospitals ke emergency desk abhi busy ya full hain. "
                "Main turant Varanasi District CMO control room aur 108 ambulance ko jod raha hoon."
            ),
        }

    async def run_triage(
        self,
        session_id: str,
        transcript: str,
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
        """Execute the 4-Agent LangGraph state machine and return a JSON-safe summary."""
        lang = detect_user_language(transcript, preferred_language=preferred_language)
        initial_state: TriagePipelineState = {
            "session_id": session_id,
            "transcript": transcript,
            "origin_landmark": origin_landmark,
            "caller_phone": caller_phone,
            "abha_or_beneficiary_id": abha_or_beneficiary_id,
            "prior_specialty_code": prior_specialty_code,
            "current_shift": current_shift,
            "caller_coordinates": caller_coordinates,
            "user_confirmed_outbound": user_confirmed_outbound,
            "location_required": location_required or (origin_landmark == ""),
            "selected_hospital_id": selected_hospital_id,
            "selected_hospital_doc": selected_hospital_doc,
            "simulated_desk_outcomes": simulated_desk_outcomes,
            "response_language": lang,
            "state_trace": [],
        }
        result: dict[str, Any] = await self._graph.ainvoke(initial_state)
        # Strip internal object keys before serialization
        return {k: v for k, v in result.items() if not k.startswith("_")}

    async def handle_gemini_tool_call(
        self, tool_name: str, args: dict[str, Any]
    ) -> dict[str, Any]:
        """Dispatch Gemini Live tool calls directly to ADK Agent 2, Agent 3, or 108 Bridge."""
        if tool_name in {"query_empanelled_hospitals", "query_specialist_roster"}:
            ranked = await self.agent2.find_top_hospitals(
                specialty_code=args.get("specialty_code", "MC"),
                origin_landmark=args.get("origin_landmark", "Varanasi_Cantt_Station"),
                requires_icu=bool(args.get("requires_icu", True)),
                current_shift=args.get("current_shift"),
                caller_coordinates=args.get("caller_coordinates"),
            )
            return {
                "hospitals": [
                    {
                        "rank": h.rank,
                        "hospital_id": h.hospital_id,
                        "hospital_name": h.hospital_name,
                        "specialist_role": h.specialist_role,
                        "icu_beds_free": h.icu_beds_free,
                        "casualty_beds_free": h.casualty_beds_free,
                        "eta_minutes": h.eta_minutes,
                        "rank_score": h.rank_score,
                    }
                    for h in ranked
                ]
            }

        if tool_name in {"initiate_outbound_desk_call", "initiate_desk_verification_call"}:
            hid = args.get("hospital_id", "HOSP9G13786")
            hosp_doc = await self.firestore.get_document("hospitals", hid)
            if not hosp_doc:
                return {"verified": False, "error": f"Unknown hospital_id {hid}"}
            ranked_item = RankedHospital(
                rank=1,
                hospital_id=hid,
                hospital_name=hosp_doc["hospital_name"],
                facility_type=hosp_doc.get("facility_type", "private_empanelled"),
                tier_rating=float(hosp_doc.get("tier_rating", 4.5)),
                matched_specialty_code="MC",
                specialist_role=args.get("specialist_role_required", "Specialist"),
                shift_window=self.agent2.get_current_ist_shift(),
                casualty_beds_free=3,
                icu_beds_free=2,
                hdu_beds_free=4,
                distance_km=7.0,
                eta_minutes=15,
                rank_score=85.0,
                casualty_desk_phone=hosp_doc.get("contact", {}).get("casualty_desk_phone", ""),
                rmo_phone=hosp_doc.get("contact", {}).get("rmo_emergency_mobile", ""),
                sip_endpoint=hosp_doc.get("contact", {}).get("sip_endpoint", ""),
                address=hosp_doc.get("address", ""),
                hospital_doc=hosp_doc,
            )
            desk_res = await self.agent3.verify_with_failover(
                ranked_hospitals=[ranked_item],
                chief_complaint=args.get("patient_chief_complaint", "Emergency"),
                required_bed_type=args.get("bed_type_required", "icu_ventilator"),
            )
            return {
                "verified": desk_res.verified,
                "confirmation_token": desk_res.confirmation_token,
                "attempts": [asdict(a) for a in desk_res.attempts],
            }

        if tool_name in {"escalate_108_emergency", "escalate_to_108_emergency"}:
            esc = await self.emergency_bridge.escalate(
                caller_phone=args.get("caller_phone", "+91-9000010001"),
                current_location_landmark=args.get(
                    "current_location_landmark", "Varanasi_Cantt_Station"
                ),
                clinical_distress_summary=args.get("clinical_distress_summary", "Critical trauma"),
                triage_urgency_level=args.get("triage_urgency_level", "CRITICAL_TRAUMA"),
                coordinates=args.get("coordinates") or args.get("caller_coordinates"),
            )
            return asdict(esc)

        return {"error": f"Unsupported tool {tool_name}"}

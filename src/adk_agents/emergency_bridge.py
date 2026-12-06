"""National 108 Emergency Bridge: warm SIP conference transfer & CAD dispatch."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import httpx

from src.services.firestore_service import FirestoreService, mask_phone


@dataclass
class EmergencyEscalationResult:
    escalated: bool
    dispatch_id: str
    node_id: str
    agency_name: str
    toll_free_pstn: str
    sip_conference_uri: str
    cad_webhook_url: str
    cad_status: str
    triage_urgency_level: str
    caller_announcement_hindi: str
    briefing_script_5s: str
    cad_payload: dict[str, Any] = field(default_factory=dict)
    timestamp_ms: int = field(default_factory=lambda: int(time.time() * 1000))


class Emergency108Bridge:
    """Initiates warm SIP conference transfer to UP 108 / 102 EMRI CAD endpoints."""

    def __init__(self, firestore_service: Optional[FirestoreService] = None) -> None:
        self.firestore = firestore_service or FirestoreService()
        self.sip_bridge_webhook = os.getenv("SIP_108_BRIDGE_WEBHOOK", "")

    async def escalate(
        self,
        caller_phone: str,
        current_location_landmark: str,
        clinical_distress_summary: str,
        triage_urgency_level: str = "CRITICAL_TRAUMA",
        coordinates: Optional[dict[str, float]] = None,
        response_language: str = "hinglish",
    ) -> EmergencyEscalationResult:
        """Select UP 108 or 102 endpoint from telephony_registry and execute warm transfer."""
        is_neonatal = triage_urgency_level == "NEONATAL_CRISIS"
        dispatch_id = "UP_102_VNS_MATERNAL" if is_neonatal else "UP_108_VNS_PRIMARY"
        node_id = "ESC_108_VNS"

        ep = await self.firestore.get_dispatch_endpoint(dispatch_id) or {}
        esc_node = await self.firestore.get_escalation_node(node_id) or {}

        sip_uri = ep.get("sip_conference_uri") or esc_node.get(
            "sip_uri", "sip:conf-vns-108@erc-up.emri-bridge.internal"
        )
        cad_url = ep.get(
            "dispatch_webhook_url",
            "https://api.erc-up.emri-bridge.internal/v1/districts/varanasi/108/dispatch",
        )
        pstn = ep.get("toll_free_pstn", "108")
        agency = esc_node.get("agency_name", "National 108 Ambulance Dispatch")

        cad_payload = {
            "district": "Varanasi",
            "state": "Uttar Pradesh",
            "urgency_level": triage_urgency_level,
            "caller_phone_masked": mask_phone(caller_phone),
            "location_landmark": current_location_landmark,
            "coordinates": coordinates or {"latitude": 25.2784, "longitude": 82.9999},
            "clinical_distress_summary": clinical_distress_summary,
            "sip_conference_uri": sip_uri,
            "warm_transfer_supported": True,
        }

        cad_status = "warm_transfer_initiated_simulated"
        if self.sip_bridge_webhook:
            try:
                async with httpx.AsyncClient(timeout=4.0) as client:
                    resp = await client.post(self.sip_bridge_webhook, json=cad_payload)
                    cad_status = (
                        "warm_transfer_connected"
                        if resp.status_code < 300
                        else f"webhook_http_{resp.status_code}"
                    )
            except Exception:
                cad_status = "sip_fallback_queued"

        announcement_msg = (
            "This is a critical emergency. I am immediately connecting you to National 108 Ambulance Dispatch. Please stay on the line."
            if response_language == "en"
            else "Yeh gambhir aapatkaal hai. Main turant aapki call National 108 "
            "Ambulance Dispatcher ko connect kar raha hoon. Kripya line par bane rahein."
        )
        briefing_5s = (
            f"AyushSync 108 Priority Handover: {triage_urgency_level} at "
            f"{current_location_landmark}. Symptoms: {clinical_distress_summary}."
        )

        return EmergencyEscalationResult(
            escalated=True,
            dispatch_id=dispatch_id,
            node_id=node_id,
            agency_name=agency,
            toll_free_pstn=pstn,
            sip_conference_uri=sip_uri,
            cad_webhook_url=cad_url,
            cad_status=cad_status,
            triage_urgency_level=triage_urgency_level,
            caller_announcement_hindi=announcement_msg,
            briefing_script_5s=briefing_5s,
            cad_payload=cad_payload,
        )

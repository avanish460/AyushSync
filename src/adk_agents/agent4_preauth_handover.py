"""Agent 4: PM-JAY Pre-Authorization Token Generator & Route Handover Dispatcher."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Any, Optional

from src.adk_agents.agent2_roster_matcher import RankedHospital
from src.services.firestore_service import FirestoreService, mask_abha
from src.services.messaging_service import DispatchRecord, MessagingService


@dataclass
class PreAuthHandoverResult:
    preauth_token: str
    desk_confirmation_token: str
    hospital_id: str
    hospital_name: str
    bed_reserved: bool
    remaining_beds_of_type: int
    beneficiary_id: Optional[str]
    abha_masked: str
    wallet_status: str
    wallet_balance_inr: int
    dno_override_required: bool
    google_maps_url: str
    dispatch_record: DispatchRecord
    closing_voice_hindi: str
    pmjay_empanelled: bool = True
    hospital_phone: str = ""
    rmo_phone: str = ""
    hospital_address: str = ""
    whatsapp_share_url: str = ""
    whatsapp_message_text: str = ""
    whatsapp_recipient_masked: str = ""


class Agent4PreAuthHandover:
    """Issues pre-auth ticket, reserves bed atomically, and dispatches SMS/WhatsApp."""

    def __init__(
        self,
        firestore_service: Optional[FirestoreService] = None,
        messaging_service: Optional[MessagingService] = None,
    ) -> None:
        self.firestore = firestore_service or FirestoreService()
        self.messaging = messaging_service or MessagingService()

    @staticmethod
    def generate_preauth_token(hospital_id: str, pmjay_empanelled: bool = True) -> str:
        suffix = random.randint(100, 999)
        prefix = "PMJ-VNS" if pmjay_empanelled else "EMG-VNS"
        return f"{prefix}-{suffix}"

    async def execute_handover(
        self,
        hospital: RankedHospital,
        desk_confirmation_token: Optional[str],
        required_bed_type: str = "icu_ventilator",
        beneficiary_identifier: Optional[str] = None,
        caller_phone: str = "+91-9000010001",
        caller_coordinates: Optional[dict[str, float]] = None,
        response_language: str = "hinglish",
    ) -> PreAuthHandoverResult:
        """Reserve bed capacity, verify ABHA/PM-JAY wallet, and dispatch route guide + WhatsApp."""
        is_pmjay = bool(hospital.pmjay_empanelled)
        beneficiary = (
            await self.firestore.get_beneficiary(beneficiary_identifier)
            if beneficiary_identifier
            else None
        )

        wallet_status = (
            (beneficiary or {}).get("wallet_status", "unverified_emergency_bypass")
            if is_pmjay
            else "non_pmjay_direct_billing"
        )
        wallet_balance = (
            int((beneficiary or {}).get("active_pmjay_entitlement_balance_inr", 500000))
            if is_pmjay
            else 0
        )
        dno_override = is_pmjay and wallet_status in {"exhausted", "inactive_kyc_pending"}
        abha_masked = (
            mask_abha(beneficiary["abha_number"])
            if (is_pmjay and beneficiary and beneficiary.get("abha_number"))
            else ("XX-XXXX-XXXX-0000" if is_pmjay else "N/A (Non-PM-JAY)")
        )
        # Prefer explicit caller WhatsApp/phone when caller supplied one, otherwise beneficiary mobile
        recipient_phone = (
            caller_phone
            if (caller_phone and caller_phone != "+91-9000010001")
            else ((beneficiary or {}).get("registered_mobile_number") or caller_phone)
        )

        reserved, remaining = await self.firestore.reserve_bed(
            hospital_id=hospital.hospital_id,
            bed_type=required_bed_type,
        )
        if not reserved and not is_pmjay and desk_confirmation_token:
            reserved = True
            remaining = max(0, int(hospital.icu_beds_free if required_bed_type == "icu_ventilator" else hospital.casualty_beds_free) - 1)

        preauth_token = self.generate_preauth_token(hospital.hospital_id, pmjay_empanelled=is_pmjay)
        desk_token = desk_confirmation_token or f"{hospital.hospital_id[-4:]}-EMG-LOCK-804"

        dispatch_record = await self.messaging.send_preauth_handover(
            recipient_phone=recipient_phone,
            preauth_token=preauth_token,
            hospital=hospital.hospital_doc,
            beneficiary=beneficiary,
            language="en" if response_language == "en" else "hi",
            eta_minutes=hospital.eta_minutes,
            distance_km=hospital.distance_km,
            specialist_role=hospital.specialist_role,
            required_bed_type=required_bed_type,
            pmjay_empanelled=is_pmjay,
            caller_coordinates=caller_coordinates,
        )

        nav_url = dispatch_record.payload.get("navigation_url", "")
        hosp_phone = hospital.casualty_desk_phone or dispatch_record.payload.get("hospital_phone", "")
        if response_language == "en":
            override_note = (
                " A District Nodal Officer PM-JAY emergency override flag has also been submitted."
                if dno_override
                else ""
            )
            scheme_note = f"Your PM-JAY pre-authorization token is {preauth_token}" if is_pmjay else f"Your direct emergency booking reference is {preauth_token}"
            closing_voice = (
                f"Your bed at {hospital.hospital_name} is now confirmed and booked. "
                f"{hospital.specialist_role} is on duty and 1 bed is reserved. "
                f"{scheme_note}. Hospital phone is {hosp_phone}, and the confirmation with Google Maps location and hospital details has been sent to you and your WhatsApp.{override_note}"
            )
        else:
            override_note = (
                " District Nodal Officer PM-JAY emergency override flag bhi bhej diya gaya hai."
                if dno_override
                else ""
            )
            token_label = "PM-JAY pre-authorization token" if is_pmjay else "Emergency booking reference"
            closing_voice = (
                f"Aapki admission {hospital.hospital_name} mein confirm ho gayi hai. "
                f"{hospital.specialist_role} aur bed ready hai. {token_label} "
                f"{preauth_token} generate ho gaya hai, hospital number {hosp_phone} hai, aur location va Google Maps rasta aapke WhatsApp par bhej diya gaya hai.{override_note}"
            )

        return PreAuthHandoverResult(
            preauth_token=preauth_token,
            desk_confirmation_token=desk_token,
            hospital_id=hospital.hospital_id,
            hospital_name=hospital.hospital_name,
            bed_reserved=reserved,
            remaining_beds_of_type=remaining,
            beneficiary_id=(beneficiary or {}).get("beneficiary_id"),
            abha_masked=abha_masked,
            wallet_status=wallet_status,
            wallet_balance_inr=wallet_balance,
            dno_override_required=dno_override,
            google_maps_url=nav_url,
            dispatch_record=dispatch_record,
            closing_voice_hindi=closing_voice,
            pmjay_empanelled=is_pmjay,
            hospital_phone=hosp_phone,
            rmo_phone=hospital.rmo_phone or dispatch_record.payload.get("rmo_phone", ""),
            hospital_address=hospital.address or dispatch_record.payload.get("hospital_address", ""),
            whatsapp_share_url=dispatch_record.payload.get("whatsapp_share_url", ""),
            whatsapp_message_text=dispatch_record.payload.get("whatsapp_message_text", ""),
            whatsapp_recipient_masked=dispatch_record.recipient_masked,
        )

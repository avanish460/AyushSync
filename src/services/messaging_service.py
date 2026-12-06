"""WhatsApp Business Platform and SMS transactional dispatch service.

Handles:
  1. Digital PM-JAY pre-authorization token & Google Maps emergency gate routing SMS/WhatsApp.
  2. High-priority asynchronous RMO alerts when a hospital casualty desk times out (>25s).
  3. Compliance PII redaction in operational logs (masked ABHA & masked phone numbers).
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Optional
from urllib.parse import quote

import httpx

from src.services.firestore_service import mask_abha, mask_phone


@dataclass
class DispatchRecord:
    message_id: str
    channel: str
    recipient_masked: str
    template_type: str
    status: str
    timestamp_ms: int
    payload: dict[str, Any] = field(default_factory=dict)


class MessagingService:
    """Async WhatsApp / SMS dispatcher using httpx."""

    def __init__(
        self,
        whatsapp_token: Optional[str] = None,
        whatsapp_phone_id: Optional[str] = None,
        sms_webhook_url: Optional[str] = None,
    ) -> None:
        self.whatsapp_token = whatsapp_token or os.getenv("WHATSAPP_TOKEN", "")
        self.whatsapp_phone_id = whatsapp_phone_id or os.getenv("WHATSAPP_PHONE_ID", "")
        self.sms_webhook_url = sms_webhook_url or os.getenv("SMS_GATEWAY_URL", "")
        self.twilio_account_sid = os.getenv("TWILIO_ACCOUNT_SID", "").strip()
        self.twilio_auth_token = os.getenv("TWILIO_AUTH_TOKEN", "").strip()
        self.twilio_whatsapp_from = os.getenv("TWILIO_WHATSAPP_FROM", "").strip()
        if (
            not self.twilio_whatsapp_from
            and os.getenv("TWILIO_WHATSAPP_ENABLED", "").lower() in {"1", "true", "yes"}
        ):
            self.twilio_whatsapp_from = "whatsapp:+14155238886"
        self.sent_ledger: list[DispatchRecord] = []

    @staticmethod
    def _normalize_e164_digits(phone: str) -> str:
        digits = re.sub(r"\D", "", phone or "")
        if len(digits) == 10:
            return f"91{digits}"
        return digits

    async def send_preauth_handover(
        self,
        recipient_phone: str,
        preauth_token: str,
        hospital: dict[str, Any],
        beneficiary: Optional[dict[str, Any]] = None,
        language: str = "hi",
        eta_minutes: Optional[int] = None,
        distance_km: Optional[float] = None,
        specialist_role: Optional[str] = None,
        required_bed_type: Optional[str] = None,
        pmjay_empanelled: Optional[bool] = None,
        caller_coordinates: Optional[dict[str, float]] = None,
    ) -> DispatchRecord:
        """Dispatch SMS + WhatsApp handover bundle with hospital location, phone & booking details."""
        gate = hospital.get("emergency_gate", {})
        if (
            caller_coordinates is not None
            and "latitude" in caller_coordinates
            and "longitude" in caller_coordinates
            and "geo_point" in hospital
        ):
            nav_url = (
                "https://www.google.com/maps/dir/?api=1"
                f"&origin={caller_coordinates['latitude']},{caller_coordinates['longitude']}"
                f"&destination={hospital['geo_point']['latitude']},{hospital['geo_point']['longitude']}"
                "&travelmode=driving"
            )
        else:
            nav_url = gate.get("google_maps_navigation_url") or (
                "https://www.google.com/maps/dir/?api=1"
                f"&destination={hospital['geo_point']['latitude']},{hospital['geo_point']['longitude']}"
                "&travelmode=driving"
            )
        rmo_phone = hospital.get("contact", {}).get("rmo_emergency_mobile", "")
        casualty_phone = hospital.get("contact", {}).get("casualty_desk_phone", "")
        hosp_name = hospital.get("hospital_name", "Emergency Hospital")
        hosp_addr = hospital.get("address", "Varanasi, Uttar Pradesh")
        is_pmjay = (
            bool(pmjay_empanelled)
            if pmjay_empanelled is not None
            else bool(hospital.get("pmjay_empanelled", True))
        )
        dist_str = f" | Distance: {distance_km} km" if distance_km is not None else ""
        eta_text = f" | ETA: {eta_minutes} min" if eta_minutes is not None else ""
        doc_text = specialist_role or "On-Duty Emergency Specialist"
        bed_label = (required_bed_type or "emergency_bed").replace("_", " ").upper()

        if language.startswith("en"):
            scheme_label = "Ayushman Bharat PM-JAY (Cashless)" if is_pmjay else "Non-Ayushman (Direct Emergency Admission)"
            body = (
                f"AyushSync Bed Confirmation [{preauth_token}]\n"
                f"Hospital: {hosp_name} ({scheme_label})\n"
                f"Doctor & Bed: {doc_text} | {bed_label} Reserved\n"
                f"Address: {hosp_addr}{dist_str}{eta_text}\n"
                f"Hospital Desk Phone: {casualty_phone} | RMO: {rmo_phone}\n"
                f"Google Maps Location: {nav_url}"
            )
        else:
            scheme_label = "Ayushman Bharat PM-JAY (Cashless)" if is_pmjay else "Non-Ayushman (Direct Emergency Admission)"
            body = (
                f"AyushSync Hospital Confirmation [{preauth_token}]\n"
                f"Hospital: {hosp_name} ({scheme_label})\n"
                f"Doctor & Bed: {doc_text} | {bed_label} Reserved\n"
                f"Pata: {hosp_addr}{dist_str}{eta_text}\n"
                f"Hospital Phone: {casualty_phone} | RMO: {rmo_phone}\n"
                f"Location / Rasta: {nav_url}"
            )

        abha_masked = (
            mask_abha(beneficiary.get("abha_number", ""))
            if beneficiary
            else "N/A"
        )

        status = "queued_simulated"
        if self.twilio_account_sid and self.twilio_auth_token and self.twilio_whatsapp_from:
            status = await self._post_twilio_whatsapp(recipient_phone, body)
        elif self.whatsapp_token and self.whatsapp_phone_id:
            status = await self._post_whatsapp_api(recipient_phone, body)
        elif self.sms_webhook_url:
            status = await self._post_sms_webhook(recipient_phone, body)

        wa_digits = self._normalize_e164_digits(recipient_phone)
        whatsapp_share_url = (
            f"https://wa.me/{wa_digits}?text={quote(body)}"
            if wa_digits
            else f"https://wa.me/?text={quote(body)}"
        )

        record = DispatchRecord(
            message_id=f"MSG-{int(time.time() * 1000)}",
            channel="whatsapp+sms",
            recipient_masked=mask_phone(recipient_phone),
            template_type="preauth_handover",
            status=status,
            timestamp_ms=int(time.time() * 1000),
            payload={
                "preauth_token": preauth_token,
                "hospital_id": hospital.get("hospital_id"),
                "hospital_name": hosp_name,
                "hospital_address": hosp_addr,
                "hospital_phone": casualty_phone,
                "rmo_phone": rmo_phone,
                "pmjay_empanelled": is_pmjay,
                "navigation_url": nav_url,
                "whatsapp_share_url": whatsapp_share_url,
                "whatsapp_message_text": body,
                "abha_masked": abha_masked,
                "message_preview": body,
            },
        )
        self.sent_ledger.append(record)
        return record

    async def send_rmo_timeout_alert(
        self,
        rmo_phone: str,
        hospital_id: str,
        hospital_name: str,
        chief_complaint: str,
        required_bed_type: str,
    ) -> DispatchRecord:
        """Send background WhatsApp/SMS emergency alert when desk call times out (>25s)."""
        body = (
            f"AYUSHSYNC URGENT ALERT [{hospital_id} - {hospital_name}]: "
            f"Casualty desk unanswered (>25s). Incoming PM-JAY emergency ({chief_complaint}) "
            f"needs {required_bed_type}. Failing over to secondary hospital."
        )
        status = "queued_simulated"
        if self.whatsapp_token and self.whatsapp_phone_id:
            status = await self._post_whatsapp_api(rmo_phone, body)

        record = DispatchRecord(
            message_id=f"RMO-ALT-{int(time.time() * 1000)}",
            channel="whatsapp_priority_alert",
            recipient_masked=mask_phone(rmo_phone),
            template_type="rmo_timeout_alert",
            status=status,
            timestamp_ms=int(time.time() * 1000),
            payload={
                "hospital_id": hospital_id,
                "hospital_name": hospital_name,
                "required_bed_type": required_bed_type,
            },
        )
        self.sent_ledger.append(record)
        return record

    async def _post_twilio_whatsapp(self, to_phone: str, text_body: str) -> str:
        digits = self._normalize_e164_digits(to_phone)
        if not digits:
            return "invalid_recipient"
        to_wa = f"whatsapp:+{digits}"
        from_wa = (
            self.twilio_whatsapp_from
            if self.twilio_whatsapp_from.startswith("whatsapp:")
            else f"whatsapp:{self.twilio_whatsapp_from}"
        )
        url = f"https://api.twilio.com/2010-04-01/Accounts/{self.twilio_account_sid}/Messages.json"
        try:
            async with httpx.AsyncClient(timeout=6.0) as client:
                resp = await client.post(
                    url,
                    auth=(self.twilio_account_sid, self.twilio_auth_token),
                    data={"From": from_wa, "To": to_wa, "Body": text_body},
                )
                return "delivered" if resp.status_code < 300 else f"twilio_http_{resp.status_code}"
        except Exception:
            return "fallback_queued"

    async def _post_whatsapp_api(self, to_phone: str, text_body: str) -> str:
        url = f"https://graph.facebook.com/v19.0/{self.whatsapp_phone_id}/messages"
        headers = {"Authorization": f"Bearer {self.whatsapp_token}"}
        payload = {
            "messaging_product": "whatsapp",
            "to": to_phone.replace("+", "").replace("-", ""),
            "type": "text",
            "text": {"body": text_body},
        }
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.post(url, headers=headers, json=payload)
                return "delivered" if resp.status_code < 300 else f"http_{resp.status_code}"
        except Exception:
            return "fallback_queued"

    async def _post_sms_webhook(self, to_phone: str, text_body: str) -> str:
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.post(
                    self.sms_webhook_url, json={"to": to_phone, "body": text_body}
                )
                return "delivered" if resp.status_code < 300 else f"http_{resp.status_code}"
        except Exception:
            return "fallback_queued"

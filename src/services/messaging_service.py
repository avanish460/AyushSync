"""WhatsApp Business Platform and SMS transactional dispatch service.

Handles:
  1. Digital PM-JAY pre-authorization token & Google Maps emergency gate routing SMS/WhatsApp.
  2. High-priority asynchronous RMO alerts when a hospital casualty desk times out (>25s).
  3. Compliance PII redaction in operational logs (masked ABHA & masked phone numbers).
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Optional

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
        self.sent_ledger: list[DispatchRecord] = []

    async def send_preauth_handover(
        self,
        recipient_phone: str,
        preauth_token: str,
        hospital: dict[str, Any],
        beneficiary: Optional[dict[str, Any]] = None,
        language: str = "hi",
        eta_minutes: Optional[int] = None,
        caller_coordinates: Optional[dict[str, float]] = None,
    ) -> DispatchRecord:
        """Dispatch SMS + WhatsApp handover bundle with emergency gate coordinates."""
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
        hosp_name = hospital.get("hospital_name", "PM-JAY Hospital")
        eta_text = f" | ETA: {eta_minutes} min" if eta_minutes is not None else ""

        if language.startswith("en") and gate.get("sms_whatsapp_template_en"):
            body = (
                f"[{preauth_token}] {gate['sms_whatsapp_template_en']} "
                f"Casualty: {casualty_phone} | RMO: {rmo_phone}{eta_text}"
            )
        else:
            hi_base = gate.get(
                "sms_whatsapp_template_hi",
                f"आयुष्मान भारत इमरजेंसी भर्ती कन्फर्म: {hosp_name}। रास्ता देखें: {nav_url}",
            )
            body = (
                f"टोकन [{preauth_token}] {hi_base} "
                f"| इमरजेंसी डेस्क: {casualty_phone} | RMO: {rmo_phone}{eta_text}"
            )

        abha_masked = (
            mask_abha(beneficiary.get("abha_number", ""))
            if beneficiary
            else "N/A"
        )

        status = "queued_simulated"
        if self.whatsapp_token and self.whatsapp_phone_id:
            status = await self._post_whatsapp_api(recipient_phone, body)
        elif self.sms_webhook_url:
            status = await self._post_sms_webhook(recipient_phone, body)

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
                "navigation_url": nav_url,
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

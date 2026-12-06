"""Firestore client wrapper with local hydrated snapshot fallback for offline/test parity.

Uses `google.cloud.firestore` when `USE_FIRESTORE_LOCAL` is false and GCP credentials
are available; otherwise serves deterministic, schema-identical documents hydrated by
`scripts/seed_firestore.py` into `data/hydrated_firestore_snapshot.json`.
"""

from __future__ import annotations

import asyncio
import copy
import json
import os
import time
from pathlib import Path
from typing import Any, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
HYDRATED_SNAPSHOT_PATH = ROOT_DIR / "data" / "hydrated_firestore_snapshot.json"

ORIGIN_ALIAS_TO_ID = {
    "vns_org_01": "VNS_ORG_01",
    "varanasi_cantt_station": "VNS_ORG_01",
    "varanasi cantt": "VNS_ORG_01",
    "cantt": "VNS_ORG_01",
    "vns_org_02": "VNS_ORG_02",
    "godowlia_chowk": "VNS_ORG_02",
    "godowlia": "VNS_ORG_02",
    "vns_org_03": "VNS_ORG_03",
    "lanka_bhu": "VNS_ORG_03",
    "lanka": "VNS_ORG_03",
    "bhu": "VNS_ORG_03",
    "vns_org_04": "VNS_ORG_04",
    "sarnath_chowk": "VNS_ORG_04",
    "sarnath": "VNS_ORG_04",
    "pandeypur": "VNS_ORG_04",
    "vns_org_05": "VNS_ORG_05",
    "babatpur_airport": "VNS_ORG_05",
    "babatpur": "VNS_ORG_05",
    "vns_org_06": "VNS_ORG_06",
    "ramnagar_chowk": "VNS_ORG_06",
    "ramnagar": "VNS_ORG_06",
}


def mask_abha(abha: str) -> str:
    """Mask 14-digit ABHA ID for compliance logging (e.g., 99-XXXX-XXXX-2001)."""
    digits = "".join(ch for ch in (abha or "") if ch.isdigit())
    if len(digits) < 6:
        return "XX-XXXX-XXXX-XXXX"
    return f"{digits[:2]}-XXXX-XXXX-{digits[-4:]}"


def mask_phone(phone: str) -> str:
    """Mask mobile number for compliance logging."""
    cleaned = (phone or "").strip()
    if len(cleaned) <= 4:
        return "****"
    return f"{cleaned[:-4]}XXXX"


class FirestoreService:
    """Async Firestore data access layer for AyushSync agents."""

    def __init__(
        self,
        project_id: Optional[str] = None,
        database: str = "(default)",
        use_local: Optional[bool] = None,
        snapshot_path: Path = HYDRATED_SNAPSHOT_PATH,
    ) -> None:
        self.project_id = project_id or os.getenv("GCP_PROJECT", "ayushsync-production")
        self.database = database or os.getenv("FIRESTORE_DB", "(default)")
        self.snapshot_path = snapshot_path

        if use_local is None:
            env_local = os.getenv("AYUSHSYNC_LOCAL_STORE", "").lower() in {"1", "true", "yes"}
            has_creds = bool(
                os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
                or os.getenv("FIRESTORE_EMULATOR_HOST")
            )
            use_local = env_local or not has_creds

        self._use_local = use_local
        self._client: Any = None
        self._store: dict[str, dict[str, dict[str, Any]]] = {}
        self._session_store: dict[str, dict[str, Any]] = {}
        self._lock = asyncio.Lock()

        if self._use_local:
            self._load_local_snapshot()
        else:
            self._init_firestore_client()

    def _init_firestore_client(self) -> None:
        try:
            from google.cloud import firestore

            self._client = firestore.Client(project=self.project_id, database=self.database)
        except Exception:
            # Graceful local snapshot fallback if GCP credentials are unavailable
            self._use_local = True
            self._load_local_snapshot()

    def _load_local_snapshot(self) -> None:
        if self.snapshot_path.exists():
            with self.snapshot_path.open("r", encoding="utf-8") as f:
                self._store = json.load(f)
        else:
            from scripts.seed_firestore import build_collections, write_dry_run_snapshot

            self._store = build_collections()
            write_dry_run_snapshot(self._store, self.snapshot_path)

    @property
    def is_local_mode(self) -> bool:
        return self._use_local

    @staticmethod
    def resolve_origin_id(origin_landmark: str) -> str:
        key = (origin_landmark or "VNS_ORG_01").strip().lower()
        if key in ORIGIN_ALIAS_TO_ID:
            return ORIGIN_ALIAS_TO_ID[key]
        for alias, oid in ORIGIN_ALIAS_TO_ID.items():
            if alias in key:
                return oid
        return "VNS_ORG_01"

    async def get_document(self, collection: str, doc_id: str) -> Optional[dict[str, Any]]:
        if self._use_local:
            doc = self._store.get(collection, {}).get(doc_id)
            return copy.deepcopy(doc) if doc is not None else None

        def _fetch() -> Optional[dict[str, Any]]:
            snap = self._client.collection(collection).document(doc_id).get()
            return snap.to_dict() if snap.exists else None

        return await asyncio.to_thread(_fetch)

    async def list_hospitals(self, active_only: bool = True) -> list[dict[str, Any]]:
        """List all registered hospitals (sorted by tier_rating descending)."""
        if self._use_local:
            results = [
                copy.deepcopy(h)
                for h in self._store.get("hospitals", {}).values()
                if not active_only or h.get("is_active", True)
            ]
            results.sort(key=lambda x: x.get("tier_rating", 0.0), reverse=True)
            return results

        def _query() -> list[dict[str, Any]]:
            ref = self._client.collection("hospitals")
            if active_only:
                ref = ref.where("is_active", "==", True)
            return [d.to_dict() for d in ref.stream()]

        docs = await asyncio.to_thread(_query)
        docs.sort(key=lambda x: x.get("tier_rating", 0.0), reverse=True)
        return docs

    async def query_hospitals_by_specialty(
        self, specialty_code: str, active_only: bool = True
    ) -> list[dict[str, Any]]:
        if self._use_local:
            results = []
            for h in self._store.get("hospitals", {}).values():
                if active_only and not h.get("is_active", True):
                    continue
                if specialty_code in h.get("empanelled_specialties", []):
                    results.append(copy.deepcopy(h))
            results.sort(key=lambda x: x.get("tier_rating", 0.0), reverse=True)
            return results

        def _query() -> list[dict[str, Any]]:
            ref = self._client.collection("hospitals")
            if active_only:
                ref = ref.where("is_active", "==", True)
            ref = ref.where("empanelled_specialties", "array_contains", specialty_code)
            return [d.to_dict() for d in ref.stream()]

        docs = await asyncio.to_thread(_query)
        docs.sort(key=lambda x: x.get("tier_rating", 0.0), reverse=True)
        return docs

    async def query_duty_roster(
        self,
        hospital_id: str,
        specialty_code: Optional[str] = None,
        shift_window: str = "night_20_08",
    ) -> list[dict[str, Any]]:
        if self._use_local:
            matches = []
            for r in self._store.get("duty_rosters", {}).values():
                if (
                    r.get("hospital_id") == hospital_id
                    and (specialty_code is None or r.get("specialty_code") == specialty_code)
                    and r.get("shift_window") == shift_window
                    and r.get("availability_status") == "on_duty"
                ):
                    matches.append(copy.deepcopy(r))
            return matches

        def _query() -> list[dict[str, Any]]:
            ref = (
                self._client.collection("duty_rosters")
                .where("hospital_id", "==", hospital_id)
                .where("shift_window", "==", shift_window)
                .where("availability_status", "==", "on_duty")
            )
            if specialty_code is not None:
                ref = ref.where("specialty_code", "==", specialty_code)
            return [d.to_dict() for d in ref.stream()]

        return await asyncio.to_thread(_query)

    async def get_bed_telemetry(self, hospital_id: str) -> Optional[dict[str, Any]]:
        return await self.get_document("bed_telemetry", hospital_id)

    async def reserve_bed(
        self, hospital_id: str, bed_type: str = "icu_ventilator"
    ) -> tuple[bool, int]:
        """Atomically decrement available bed counter by 1 on pre-auth confirmation."""
        field_map = {
            "casualty_triage": "casualty_triage_beds",
            "icu_ventilator": "icu_ventilator_beds",
            "hdu_oxygen": "hdu_oxygen_beds",
        }
        field = field_map.get(bed_type, "casualty_triage_beds")

        if self._use_local:
            async with self._lock:
                tel = self._store.get("bed_telemetry", {}).get(hospital_id)
                if not tel:
                    return False, 0
                bucket = tel.get(field, {})
                avail = int(bucket.get("available", 0))
                if avail <= 0:
                    return False, 0
                bucket["available"] = avail - 1
                return True, bucket["available"]

        def _txn_reserve() -> tuple[bool, int]:
            from google.cloud import firestore

            doc_ref = self._client.collection("bed_telemetry").document(hospital_id)
            transaction = self._client.transaction()

            @firestore.transactional
            def _update(txn: Any) -> tuple[bool, int]:
                snap = doc_ref.get(transaction=txn)
                if not snap.exists:
                    return False, 0
                data = snap.to_dict()
                bucket = data.get(field, {})
                avail = int(bucket.get("available", 0))
                if avail <= 0:
                    return False, 0
                new_avail = avail - 1
                txn.update(doc_ref, {f"{field}.available": new_avail})
                return True, new_avail

            return _update(transaction)

        return await asyncio.to_thread(_txn_reserve)

    async def get_routing_vector(
        self, origin_landmark: str, hospital_id: str
    ) -> Optional[dict[str, Any]]:
        origin_id = self.resolve_origin_id(origin_landmark)
        return await self.get_document("routing_matrix", f"{origin_id}__{hospital_id}")

    async def get_routes_for_origin(self, origin_landmark: str) -> dict[str, dict[str, Any]]:
        origin_id = self.resolve_origin_id(origin_landmark)
        if self._use_local:
            return {
                r["hospital_id"]: copy.deepcopy(r)
                for r in self._store.get("routing_matrix", {}).values()
                if r.get("origin_id") == origin_id
            }

        def _query() -> dict[str, dict[str, Any]]:
            ref = self._client.collection("routing_matrix").where("origin_id", "==", origin_id)
            return {d.to_dict()["hospital_id"]: d.to_dict() for d in ref.stream()}

        return await asyncio.to_thread(_query)

    async def get_beneficiary(self, identifier: str) -> Optional[dict[str, Any]]:
        """Look up beneficiary by beneficiary_id, 14-digit ABHA number, or PM-JAY card ID."""
        cleaned = (identifier or "").strip()
        if not cleaned:
            return None
        norm_digits = "".join(ch for ch in cleaned if ch.isdigit())

        if self._use_local:
            bens = self._store.get("beneficiaries", {})
            if cleaned in bens:
                return copy.deepcopy(bens[cleaned])
            for b in bens.values():
                if (
                    b.get("abha_number") == norm_digits
                    or b.get("abha_number_formatted") == cleaned
                    or b.get("pmjay_golden_card_id") == cleaned
                    or b.get("registered_mobile_number") == cleaned
                ):
                    return copy.deepcopy(b)
            return None

        doc = await self.get_document("beneficiaries", cleaned)
        if doc:
            return doc

        def _search() -> Optional[dict[str, Any]]:
            col = self._client.collection("beneficiaries")
            for field, val in [
                ("abha_number", norm_digits),
                ("pmjay_golden_card_id", cleaned),
                ("registered_mobile_number", cleaned),
            ]:
                if not val:
                    continue
                docs = list(col.where(field, "==", val).limit(1).stream())
                if docs:
                    return docs[0].to_dict()
            return None

        return await asyncio.to_thread(_search)

    async def list_hbp_packages(self) -> list[dict[str, Any]]:
        if self._use_local:
            return [copy.deepcopy(v) for v in self._store.get("hbp_packages", {}).values()]

        def _fetch() -> list[dict[str, Any]]:
            return [d.to_dict() for d in self._client.collection("hbp_packages").stream()]

        return await asyncio.to_thread(_fetch)

    async def get_hbp_package(self, specialty_code: str) -> Optional[dict[str, Any]]:
        return await self.get_document("hbp_packages", specialty_code)

    async def get_telephony_simulations(self) -> list[dict[str, Any]]:
        if self._use_local:
            return [
                copy.deepcopy(v)
                for v in self._store.get("telephony_registry", {}).values()
                if v.get("record_type") == "call_simulation_script"
            ]

        def _query() -> list[dict[str, Any]]:
            ref = self._client.collection("telephony_registry").where(
                "record_type", "==", "call_simulation_script"
            )
            return [d.to_dict() for d in ref.stream()]

        return await asyncio.to_thread(_query)

    async def get_escalation_node(self, node_id: str) -> Optional[dict[str, Any]]:
        return await self.get_document("telephony_registry", node_id)

    async def get_dispatch_endpoint(self, dispatch_id: str) -> Optional[dict[str, Any]]:
        return await self.get_document("telephony_registry", dispatch_id)

    async def save_session_state(
        self, session_id: str, state: dict[str, Any], ttl_seconds: int = 180
    ) -> None:
        payload = {
            **copy.deepcopy(state),
            "session_id": session_id,
            "expires_at_epoch": time.time() + ttl_seconds,
        }
        if self._use_local:
            self._session_store[session_id] = payload
            return

        def _save() -> None:
            self._client.collection("triage_sessions").document(session_id).set(payload, merge=True)

        await asyncio.to_thread(_save)

    async def load_session_state(self, session_id: str) -> Optional[dict[str, Any]]:
        if self._use_local:
            data = self._session_store.get(session_id)
            if not data or data.get("expires_at_epoch", 0) < time.time():
                return None
            return copy.deepcopy(data)

        def _load() -> Optional[dict[str, Any]]:
            snap = self._client.collection("triage_sessions").document(session_id).get()
            if not snap.exists:
                return None
            data = snap.to_dict()
            if data.get("expires_at_epoch", 0) < time.time():
                return None
            return data

        return await asyncio.to_thread(_load)

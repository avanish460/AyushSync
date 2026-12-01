"""Agent 2: Clinical & Specialist Roster Matcher.

Queries Firestore `hospitals`, `duty_rosters`, `bed_telemetry`, and `routing_matrix`
to rank the top-3 verified Varanasi PM-JAY facilities with active on-duty specialists
and available critical care beds.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from src.services.firestore_service import FirestoreService

IST_TZ = timezone(timedelta(hours=5, minutes=30))

# Clinical specialty fallback chain for HBP 2.2 sub-specialties routed to tertiary teams
CLINICAL_FALLBACK_SPECIALTY_MAP: dict[str, list[str]] = {
    "ST": ["SN", "SB", "ER", "SG"],
    "IN": ["SN", "MC", "ER"],
    "BM": ["ST", "SG", "ER"],
    "MN": ["MP", "SO", "ER"],
    "SP": ["ST", "SG", "SB", "ER"],
    "SL": ["ER", "SG"],
    "SM": ["SG", "ST", "ER"],
    "SS": ["SG", "MP", "ER"],
    "ID": ["MG", "ER"],
    "MM": ["MG", "ER"],
    "OT": ["SU", "SG", "MC"],
    "US": ["SG", "ER"],
}


@dataclass
class RankedHospital:
    rank: int
    hospital_id: str
    hospital_name: str
    facility_type: str
    tier_rating: float
    matched_specialty_code: str
    specialist_role: str
    shift_window: str
    casualty_beds_free: int
    icu_beds_free: int
    hdu_beds_free: int
    distance_km: float
    eta_minutes: int
    rank_score: float
    casualty_desk_phone: str
    rmo_phone: str
    sip_endpoint: str
    address: str
    hospital_doc: dict[str, Any]


class Agent2RosterMatcher:
    """Ranks top-3 PM-JAY facilities by DriveTime, ICU beds, and TierRating."""

    def __init__(self, firestore_service: Optional[FirestoreService] = None) -> None:
        self.firestore = firestore_service or FirestoreService()

    @staticmethod
    def get_current_ist_shift(now: Optional[datetime] = None) -> str:
        dt = now.astimezone(IST_TZ) if now else datetime.now(IST_TZ)
        return "day_08_20" if 8 <= dt.hour < 20 else "night_20_08"

    @staticmethod
    def compute_rank_score(
        drive_time_min: int,
        icu_beds_free: int,
        tier_rating: float,
        max_drive_min: float = 35.0,
        prefer_nearest: bool = False,
    ) -> float:
        """Compute weighted suitability score per spec:
        Rank Score = (DriveTime_norm * 0.4) + (ICU_Beds_norm * 0.3) + (TierRating_norm * 0.3).
        When caller overrides for nearest facility, increases DriveTime weight to 0.70.
        """
        drive_norm = max(0.0, 1.0 - (min(drive_time_min, max_drive_min) / max_drive_min))
        icu_norm = min(1.0, max(0.0, icu_beds_free) / 6.0)
        tier_norm = min(1.0, max(0.0, tier_rating) / 5.0)
        if prefer_nearest:
            score = (drive_norm * 0.70) + (icu_norm * 0.15) + (tier_norm * 0.15)
        else:
            score = (drive_norm * 0.4) + (icu_norm * 0.3) + (tier_norm * 0.3)
        return round(score * 100.0, 2)

    async def find_top_hospitals(
        self,
        specialty_code: str,
        origin_landmark: str,
        requires_icu: bool = True,
        current_shift: Optional[str] = None,
        top_k: int = 3,
        prefer_nearest: bool = False,
        exclude_hospital_ids: Optional[set[str]] = None,
    ) -> list[RankedHospital]:
        """Query hospitals, active shift rosters, beds, and routing vectors to rank top-3."""
        shift = current_shift or self.get_current_ist_shift()
        is_night = shift == "night_20_08"
        excluded = exclude_hospital_ids or set()

        candidate_codes = [specialty_code] + CLINICAL_FALLBACK_SPECIALTY_MAP.get(
            specialty_code, ["ER", "SG"]
        )
        routes_by_hosp = await self.firestore.get_routes_for_origin(origin_landmark)

        candidates_map: dict[str, RankedHospital] = {}

        for code in candidate_codes:
            hospitals = await self.firestore.query_hospitals_by_specialty(code, active_only=True)
            for hosp in hospitals:
                hid = hosp["hospital_id"]
                if hid in candidates_map or hid in excluded:
                    continue

                roster_slots = await self.firestore.query_duty_roster(
                    hospital_id=hid,
                    specialty_code=code,
                    shift_window=shift,
                )
                if not roster_slots:
                    continue

                bed_tel = await self.firestore.get_bed_telemetry(hid)
                if not bed_tel:
                    continue

                casualty_free = int(bed_tel.get("casualty_triage_beds", {}).get("available", 0))
                icu_free = int(bed_tel.get("icu_ventilator_beds", {}).get("available", 0))
                hdu_free = int(bed_tel.get("hdu_oxygen_beds", {}).get("available", 0))

                if casualty_free <= 0:
                    continue
                if requires_icu and icu_free <= 0:
                    continue

                route = routes_by_hosp.get(hid, {})
                distance_km = float(route.get("road_distance_km", 10.0))
                eta_min = int(
                    route.get("night_travel_time_min" if is_night else "peak_travel_time_min", 20)
                )
                tier_rating = float(hosp.get("tier_rating", 4.0))

                # Small exact-specialty bonus so direct HBP match beats fallback specialty
                exact_bonus = 8.0 if (code == specialty_code and not prefer_nearest) else 0.0
                rank_score = (
                    self.compute_rank_score(
                        eta_min, icu_free, tier_rating, prefer_nearest=prefer_nearest
                    )
                    + exact_bonus
                )

                contact = hosp.get("contact", {})
                candidates_map[hid] = RankedHospital(
                    rank=0,
                    hospital_id=hid,
                    hospital_name=hosp["hospital_name"],
                    facility_type=hosp.get("facility_type", "private_empanelled"),
                    tier_rating=tier_rating,
                    matched_specialty_code=code,
                    specialist_role=roster_slots[0]["specialist_role"],
                    shift_window=shift,
                    casualty_beds_free=casualty_free,
                    icu_beds_free=icu_free,
                    hdu_beds_free=hdu_free,
                    distance_km=distance_km,
                    eta_minutes=eta_min,
                    rank_score=round(rank_score, 2),
                    casualty_desk_phone=contact.get("casualty_desk_phone", ""),
                    rmo_phone=contact.get("rmo_emergency_mobile", ""),
                    sip_endpoint=contact.get("sip_endpoint", ""),
                    address=hosp.get("address", ""),
                    hospital_doc=hosp,
                )

            if len(candidates_map) >= top_k and code == specialty_code:
                break

        ranked = sorted(
            candidates_map.values(),
            key=lambda h: (h.rank_score, -h.eta_minutes, h.icu_beds_free),
            reverse=True,
        )[:top_k]

        for idx, item in enumerate(ranked, start=1):
            item.rank = idx
        return ranked

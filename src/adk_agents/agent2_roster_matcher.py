"""Agent 2: Clinical & Specialist Roster Matcher.

Queries Firestore `hospitals`, `duty_rosters`, `bed_telemetry`, and `routing_matrix`
to rank the top-3 verified Varanasi PM-JAY facilities with active on-duty specialists
and available critical care beds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from src.services.firestore_service import FirestoreService
from src.services.hospital_catalog import (
    NON_AYUSHMAN_VARANASI_HOSPITALS,
    format_location_label,
    resolve_origin_coordinates,
)

IST_TZ = timezone(timedelta(hours=5, minutes=30))
ROAD_TORTUOSITY_FACTOR = 1.32
PEAK_SPEED_KMPH = 27.6
NIGHT_SPEED_KMPH = 42.0


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in kilometers between two WGS84 points."""
    earth_radius_km = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * earth_radius_km * math.asin(math.sqrt(a))


def compute_live_route_metrics(
    caller_lat: float,
    caller_lon: float,
    hosp_lat: float,
    hosp_lon: float,
    is_night: bool,
) -> tuple[float, int]:
    """Estimate Varanasi road distance (km) and travel time (min) from live GPS."""
    straight_km = haversine_km(caller_lat, caller_lon, hosp_lat, hosp_lon)
    road_km = round(straight_km * ROAD_TORTUOSITY_FACTOR, 2)
    speed_kmph = NIGHT_SPEED_KMPH if is_night else PEAK_SPEED_KMPH
    eta_min = max(2, round((road_km / speed_kmph) * 60))
    return road_km, eta_min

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
    is_open_24x7: bool = True
    pmjay_empanelled: bool = True
    doctor_status: str = "on_duty"
    shift_window_display: str = ""
    verification_source: str = ""


@dataclass
class RadiusDiscoveryResult:
    location_label: str
    radius_km: float
    nearest_ayushman_km: Optional[float]
    ayushman_under_10km: list[RankedHospital]
    non_ayushman_closer: list[RankedHospital]
    non_ayushman_under_10km: list[RankedHospital]
    all_candidates_by_id: dict[str, RankedHospital]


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
        caller_coordinates: Optional[dict[str, float]] = None,
    ) -> list[RankedHospital]:
        """Query hospitals, active shift rosters, beds, and routing vectors to rank top-3."""
        shift = current_shift or self.get_current_ist_shift()
        is_night = shift == "night_20_08"
        excluded = exclude_hospital_ids or set()
        use_live_gps = (
            caller_coordinates is not None
            and "latitude" in caller_coordinates
            and "longitude" in caller_coordinates
        )

        candidate_codes = [specialty_code] + CLINICAL_FALLBACK_SPECIALTY_MAP.get(
            specialty_code, ["ER", "SG"]
        )
        routes_by_hosp = (
            {}
            if use_live_gps
            else await self.firestore.get_routes_for_origin(origin_landmark)
        )

        candidates_map: dict[str, RankedHospital] = {}

        for code in candidate_codes:
            hospitals = await self.firestore.query_hospitals_by_specialty(code, active_only=True)
            for hosp in hospitals:
                hid = hosp["hospital_id"]
                if hid in candidates_map or hid in excluded:
                    continue
                # Verify hospital is open for emergency care during the active shift
                if is_night and not hosp.get("emergency_24x7", True):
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

                geo = hosp.get("geo_point", {})
                if use_live_gps and "latitude" in geo and "longitude" in geo:
                    distance_km, eta_min = compute_live_route_metrics(
                        float(caller_coordinates["latitude"]),
                        float(caller_coordinates["longitude"]),
                        float(geo["latitude"]),
                        float(geo["longitude"]),
                        is_night=is_night,
                    )
                else:
                    route = routes_by_hosp.get(hid, {})
                    if route:
                        distance_km = float(route.get("road_distance_km", 10.0))
                        eta_min = int(
                            route.get("night_travel_time_min" if is_night else "peak_travel_time_min", 20)
                        )
                    else:
                        origin_coords = resolve_origin_coordinates(origin_landmark)
                        if origin_coords and "latitude" in geo and "longitude" in geo:
                            distance_km, eta_min = compute_live_route_metrics(
                                origin_coords[0],
                                origin_coords[1],
                                float(geo["latitude"]),
                                float(geo["longitude"]),
                                is_night=is_night,
                            )
                        else:
                            distance_km = 10.0
                            eta_min = 20
                tier_rating = float(hosp.get("tier_rating", 4.0))

                # Small exact-specialty bonus so direct HBP match beats fallback specialty
                exact_bonus = 8.0 if (code == specialty_code and not prefer_nearest) else 0.0
                rank_score = (
                    self.compute_rank_score(
                        eta_min,
                        icu_free,
                        tier_rating,
                        prefer_nearest=(prefer_nearest or use_live_gps),
                    )
                    + exact_bonus
                )

                contact = hosp.get("contact", {})
                slot0 = roster_slots[0]
                candidates_map[hid] = RankedHospital(
                    rank=0,
                    hospital_id=hid,
                    hospital_name=hosp["hospital_name"],
                    facility_type=hosp.get("facility_type", "private_empanelled"),
                    tier_rating=tier_rating,
                    matched_specialty_code=code,
                    specialist_role=slot0["specialist_role"],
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
                    is_open_24x7=bool(hosp.get("emergency_24x7", True)),
                    pmjay_empanelled=True,
                    doctor_status=str(slot0.get("availability_status", "on_duty")),
                    shift_window_display=str(slot0.get("shift_window_display", shift)),
                    verification_source=str(slot0.get("verification_source", "pmjay_roster_sync")),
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

    async def find_hospitals_within_radius(
        self,
        specialty_code: str,
        origin_landmark: str,
        requires_icu: bool = True,
        current_shift: Optional[str] = None,
        max_radius_km: float = 10.0,
        exclude_hospital_ids: Optional[set[str]] = None,
        caller_coordinates: Optional[dict[str, float]] = None,
    ) -> RadiusDiscoveryResult:
        """Discover all open PM-JAY hospitals <= max_radius_km AND closer Non-PM-JAY options."""
        shift = current_shift or self.get_current_ist_shift()
        is_night = shift == "night_20_08"
        excluded = exclude_hospital_ids or set()
        origin_coords = resolve_origin_coordinates(origin_landmark, caller_coordinates)

        all_pmjay = await self.find_top_hospitals(
            specialty_code=specialty_code,
            origin_landmark=origin_landmark,
            requires_icu=requires_icu,
            current_shift=shift,
            top_k=50,
            prefer_nearest=True,
            exclude_hospital_ids=excluded,
            caller_coordinates=caller_coordinates,
        )
        pmjay_under_10 = sorted(
            [h for h in all_pmjay if h.distance_km <= max_radius_km],
            key=lambda h: (h.distance_km, h.eta_minutes, -h.icu_beds_free),
        )
        for idx, h in enumerate(pmjay_under_10, start=1):
            h.rank = idx

        # Determine threshold for "closer than the Ayushman hospital"
        if pmjay_under_10:
            nearest_ayushman_km: Optional[float] = pmjay_under_10[0].distance_km
        elif all_pmjay:
            nearest_ayushman_km = min(h.distance_km for h in all_pmjay)
        else:
            nearest_ayushman_km = None

        non_ayushman_under_10: list[RankedHospital] = []
        if origin_coords is not None:
            o_lat, o_lon = origin_coords
            for raw in NON_AYUSHMAN_VARANASI_HOSPITALS:
                hid = raw["hospital_id"]
                if hid in excluded:
                    continue
                if is_night and not raw.get("emergency_24x7", True):
                    continue
                if requires_icu and int(raw.get("icu_beds_free", 0)) <= 0:
                    continue
                geo = raw["geo_point"]
                dist_km, eta_min = compute_live_route_metrics(
                    o_lat, o_lon, float(geo["latitude"]), float(geo["longitude"]), is_night=is_night
                )
                if dist_km > max_radius_km:
                    continue
                spec_roles = raw.get("specialist_roles", {})
                role = spec_roles.get(specialty_code) or raw.get("default_specialist", "Emergency Physician")
                doc_copy = dict(raw)
                doc_copy["emergency_gate"] = {
                    "google_maps_navigation_url": (
                        "https://www.google.com/maps/dir/?api=1"
                        f"&origin={o_lat},{o_lon}"
                        f"&destination={geo['latitude']},{geo['longitude']}"
                        "&travelmode=driving"
                    )
                }
                non_ayushman_under_10.append(
                    RankedHospital(
                        rank=0,
                        hospital_id=hid,
                        hospital_name=raw["hospital_name"],
                        facility_type=raw.get("facility_type", "private_non_pmjay"),
                        tier_rating=float(raw.get("tier_rating", 4.0)),
                        matched_specialty_code=specialty_code,
                        specialist_role=role,
                        shift_window=shift,
                        casualty_beds_free=int(raw.get("casualty_beds_free", 2)),
                        icu_beds_free=int(raw.get("icu_beds_free", 1)),
                        hdu_beds_free=int(raw.get("hdu_beds_free", 2)),
                        distance_km=dist_km,
                        eta_minutes=eta_min,
                        rank_score=round(max(10.0, 100.0 - dist_km * 7.5), 2),
                        casualty_desk_phone=raw["contact"]["casualty_desk_phone"],
                        rmo_phone=raw["contact"]["rmo_emergency_mobile"],
                        sip_endpoint=raw["contact"]["sip_endpoint"],
                        address=raw["address"],
                        hospital_doc=doc_copy,
                        is_open_24x7=bool(raw.get("emergency_24x7", True)),
                        pmjay_empanelled=False,
                        doctor_status="on_duty",
                        shift_window_display="24x7 Emergency" if is_night else "Day Shift",
                        verification_source="Local Non-PM-JAY Registry",
                    )
                )

        non_ayushman_under_10.sort(key=lambda h: (h.distance_km, h.eta_minutes))
        for idx, h in enumerate(non_ayushman_under_10, start=1):
            h.rank = idx

        non_ayushman_closer = [
            h
            for h in non_ayushman_under_10
            if (nearest_ayushman_km is None or h.distance_km < nearest_ayushman_km)
        ]

        candidates_by_id: dict[str, RankedHospital] = {h.hospital_id: h for h in all_pmjay}
        for h in non_ayushman_under_10:
            candidates_by_id[h.hospital_id] = h

        return RadiusDiscoveryResult(
            location_label=format_location_label(origin_landmark, caller_coordinates),
            radius_km=max_radius_km,
            nearest_ayushman_km=nearest_ayushman_km,
            ayushman_under_10km=pmjay_under_10,
            non_ayushman_closer=non_ayushman_closer,
            non_ayushman_under_10km=non_ayushman_under_10,
            all_candidates_by_id=candidates_by_id,
        )

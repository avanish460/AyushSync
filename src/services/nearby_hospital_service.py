"""Live nearby open-hospital discovery across Varanasi PM-JAY registry and OpenStreetMap.

Handles:
  1. Nearest currently-open hospital ranking around live GPS coordinates or a Varanasi landmark,
     filtering out closed non-24x7 facilities during night shift (20:00–08:00 IST).
  2. External OpenStreetMap Overpass API fallback when caller GPS is outside Varanasi (> 45 km),
     parsing `opening_hours` / `emergency=yes` tags against current IST day/time.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Optional

import httpx

from src.adk_agents.agent2_roster_matcher import (
    IST_TZ,
    compute_live_route_metrics,
    haversine_km,
)
from src.services.firestore_service import FirestoreService

VARANASI_CENTER = (25.3176, 82.9739)
VARANASI_RADIUS_KM = 45.0

OVERPASS_ENDPOINTS = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
)

OSM_DAY_INDEX = {"mo": 0, "tu": 1, "we": 2, "th": 3, "fr": 4, "sa": 5, "su": 6}


def _build_google_maps_url(
    dest_lat: Optional[float],
    dest_lon: Optional[float],
    origin_coords: Optional[dict[str, float]] = None,
) -> str:
    if dest_lat is None or dest_lon is None:
        return ""
    if origin_coords and "latitude" in origin_coords and "longitude" in origin_coords:
        return (
            "https://www.google.com/maps/dir/?api=1"
            f"&origin={origin_coords['latitude']},{origin_coords['longitude']}"
            f"&destination={dest_lat},{dest_lon}&travelmode=driving"
        )
    return f"https://www.google.com/maps/dir/?api=1&destination={dest_lat},{dest_lon}&travelmode=driving"


def _parse_hhmm_minutes(hhmm: str) -> Optional[int]:
    try:
        hh, mm = hhmm.split(":")
        return int(hh) * 60 + int(mm)
    except ValueError:
        return None


def _weekday_matches_spec(spec: str, weekday_idx: int) -> bool:
    """Match OSM weekday expressions like 'Mo-Sa', 'Mo,We,Fr', 'Mo-Su'."""
    for part in spec.lower().split(","):
        part = part.strip()
        if "-" in part:
            bounds = part.split("-", 1)
            start_i = OSM_DAY_INDEX.get(bounds[0][:2])
            end_i = OSM_DAY_INDEX.get(bounds[1][:2])
            if start_i is None or end_i is None:
                continue
            if start_i <= end_i and start_i <= weekday_idx <= end_i:
                return True
            if start_i > end_i and (weekday_idx >= start_i or weekday_idx <= end_i):
                return True
        else:
            idx = OSM_DAY_INDEX.get(part[:2])
            if idx == weekday_idx:
                return True
    return False


def evaluate_osm_opening_hours(
    tags: dict[str, Any], now: Optional[datetime] = None
) -> tuple[Optional[bool], str, bool]:
    """Evaluate OSM `opening_hours` + `emergency` tags against IST current time.

    Returns `(is_open_now, status_label, is_open_24x7)`:
      - `True` = confirmed open now
      - `False` = confirmed closed now
      - `None` = hours unlisted (treat conservatively)
    """
    dt = now.astimezone(IST_TZ) if now else datetime.now(IST_TZ)
    raw_hours = str(tags.get("opening_hours") or "").strip()
    emergency_tag = str(tags.get("emergency") or "").strip().lower()

    if raw_hours == "24/7" or "24/7" in raw_hours.lower():
        return True, "Open 24x7", True
    if emergency_tag == "yes" and not raw_hours:
        return True, "Emergency Open 24x7", True

    if not raw_hours:
        return None, "Verify Timings (Hours unlisted)", False

    cur_mins = dt.hour * 60 + dt.minute
    weekday_idx = dt.weekday()
    matched_any_rule = False

    for rule in raw_hours.split(";"):
        rule_s = rule.strip()
        if not rule_s:
            continue
        if "off" in rule_s.lower() or "closed" in rule_s.lower():
            day_m = re.match(r"^([A-Za-z,\-]+)\s+(?:off|closed)", rule_s, re.IGNORECASE)
            if day_m and _weekday_matches_spec(day_m.group(1), weekday_idx):
                return False, f"Closed Today ({rule_s})", False
            continue

        rule_m = re.match(
            r"^(?:([A-Za-z,\-]+)\s+)?(\d{1,2}:\d{2})\s*-\s*(\d{1,2}:\d{2})$",
            rule_s,
        )
        if not rule_m:
            continue
        matched_any_rule = True
        days_spec, start_str, end_str = rule_m.groups()
        if days_spec and not _weekday_matches_spec(days_spec, weekday_idx):
            continue
        start_m = _parse_hhmm_minutes(start_str)
        end_m = _parse_hhmm_minutes(end_str)
        if start_m is None or end_m is None:
            continue
        if end_m < start_m:  # Overnight window (e.g., 20:00-08:00)
            if cur_mins >= start_m or cur_mins <= end_m:
                return True, f"Open Now ({start_str}-{end_str})", False
        elif start_m <= cur_mins <= end_m:
            return True, f"Open Now ({start_str}-{end_str})", False

    if matched_any_rule:
        return False, f"Closed Now ({raw_hours})", False
    return None, f"Check Hours ({raw_hours})", False


class NearbyHospitalService:
    """Finds nearby open hospitals around live GPS or selected Varanasi zone."""

    def __init__(
        self,
        firestore_service: Optional[FirestoreService] = None,
        http_transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> None:
        self.firestore = firestore_service or FirestoreService()
        self.http_transport = http_transport

    @staticmethod
    def is_within_varanasi(caller_coordinates: Optional[dict[str, float]]) -> bool:
        if not caller_coordinates or "latitude" not in caller_coordinates or "longitude" not in caller_coordinates:
            return True
        dist = haversine_km(
            float(caller_coordinates["latitude"]),
            float(caller_coordinates["longitude"]),
            VARANASI_CENTER[0],
            VARANASI_CENTER[1],
        )
        return dist <= VARANASI_RADIUS_KM

    async def find_nearby_open_hospitals(
        self,
        origin_landmark: str = "Varanasi_Cantt_Station",
        caller_coordinates: Optional[dict[str, float]] = None,
        current_shift: Optional[str] = None,
        now: Optional[datetime] = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Return currently-open hospitals ranked strictly by shortest road distance/ETA."""
        dt = now.astimezone(IST_TZ) if now else datetime.now(IST_TZ)
        shift = current_shift or ("day_08_20" if 8 <= dt.hour < 20 else "night_20_08")
        is_night = shift == "night_20_08"

        use_live_gps = (
            caller_coordinates is not None
            and "latitude" in caller_coordinates
            and "longitude" in caller_coordinates
        )

        if not self.is_within_varanasi(caller_coordinates):
            osm_items = await self._query_osm_nearby_hospitals(
                float(caller_coordinates["latitude"]),
                float(caller_coordinates["longitude"]),
                dt=dt,
                is_night=is_night,
                top_k=top_k,
            )
            if osm_items:
                return {
                    "mode": "osm_live",
                    "used_live_gps": True,
                    "shift": shift,
                    "checked_time_ist": dt.strftime("%I:%M %p IST"),
                    "hospitals": osm_items,
                }

        hospitals = await self.firestore.list_hospitals(active_only=True)
        routes_by_hosp = {} if use_live_gps else await self.firestore.get_routes_for_origin(origin_landmark)

        candidates: list[dict[str, Any]] = []
        for hosp in hospitals:
            is_24x7 = bool(hosp.get("emergency_24x7", True))
            if is_night and not is_24x7:
                continue

            geo = hosp.get("geo_point", {})
            dest_lat = geo.get("latitude")
            dest_lon = geo.get("longitude")
            if use_live_gps and dest_lat is not None and dest_lon is not None:
                distance_km, eta_min = compute_live_route_metrics(
                    float(caller_coordinates["latitude"]),
                    float(caller_coordinates["longitude"]),
                    float(dest_lat),
                    float(dest_lon),
                    is_night=is_night,
                )
            else:
                route = routes_by_hosp.get(hosp["hospital_id"], {})
                distance_km = float(route.get("road_distance_km", 10.0))
                eta_min = int(
                    route.get("night_travel_time_min" if is_night else "peak_travel_time_min", 20)
                )

            hid = hosp["hospital_id"]
            tel = await self.firestore.get_bed_telemetry(hid) or {}
            icu_free = int(tel.get("icu_ventilator_beds", {}).get("available", 0))
            cas_free = int(tel.get("casualty_triage_beds", {}).get("available", 0))
            roster = await self.firestore.query_duty_roster(hid, specialty_code=None, shift_window=shift)
            slot0 = roster[0] if roster else {}
            contact = hosp.get("contact", {})

            candidates.append(
                {
                    "hospital_id": hid,
                    "hospital_name": hosp["hospital_name"],
                    "facility_type": hosp.get("facility_type", "private_empanelled"),
                    "tier_rating": float(hosp.get("tier_rating", 4.0)),
                    "matched_specialty_code": slot0.get("specialty_code", "ER"),
                    "specialist_role": slot0.get("specialist_role", "Emergency Medical Officer"),
                    "doctor_status": slot0.get("availability_status", "on_duty" if slot0 else "verify_at_desk"),
                    "shift_window": shift,
                    "icu_beds_free": icu_free,
                    "casualty_beds_free": cas_free,
                    "distance_km": distance_km,
                    "eta_minutes": eta_min,
                    "casualty_desk_phone": contact.get("casualty_desk_phone") or contact.get("reception_phone", "N/A"),
                    "address": hosp.get("address", ""),
                    "is_open_24x7": is_24x7,
                    "open_now": True,
                    "open_status_label": "Open 24x7" if is_24x7 else "Open (Day Hours)",
                    "pmjay_empanelled": True,
                    "google_maps_url": _build_google_maps_url(dest_lat, dest_lon, caller_coordinates if use_live_gps else None),
                    "verification_source": "Firestore PM-JAY Registry",
                }
            )

        candidates.sort(key=lambda h: (h["eta_minutes"], h["distance_km"], -h["tier_rating"]))
        top = candidates[:top_k]
        for idx, item in enumerate(top, start=1):
            item["rank"] = idx

        return {
            "mode": "varanasi_firestore",
            "used_live_gps": use_live_gps,
            "shift": shift,
            "checked_time_ist": dt.strftime("%I:%M %p IST"),
            "hospitals": top,
        }

    async def _query_osm_nearby_hospitals(
        self,
        lat: float,
        lon: float,
        dt: datetime,
        is_night: bool,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Query OpenStreetMap Overpass API for real hospitals near arbitrary GPS coordinates."""
        for radius_m in (10000, 25000):
            query = (
                f"[out:json][timeout:6];"
                f'(node["amenity"~"^(hospital|clinic)$"](around:{radius_m},{lat},{lon});'
                f'way["amenity"~"^(hospital|clinic)$"](around:{radius_m},{lat},{lon}););'
                f"out center 25;"
            )
            elements: list[dict[str, Any]] = []
            async with httpx.AsyncClient(timeout=6.5, transport=self.http_transport) as client:
                for endpoint in OVERPASS_ENDPOINTS:
                    try:
                        resp = await client.post(endpoint, data={"data": query})
                        if resp.status_code == 200:
                            data = resp.json()
                            elements = data.get("elements", [])
                            if elements:
                                break
                    except Exception:
                        continue

            if not elements:
                continue

            parsed: list[dict[str, Any]] = []
            seen_names: set[str] = set()
            for elem in elements:
                tags = elem.get("tags") or {}
                name = str(tags.get("name") or "").strip()
                if not name:
                    continue
                norm_name = name.lower()
                if norm_name in seen_names:
                    continue

                e_lat = elem.get("lat") if elem.get("lat") is not None else (elem.get("center") or {}).get("lat")
                e_lon = elem.get("lon") if elem.get("lon") is not None else (elem.get("center") or {}).get("lon")
                if e_lat is None or e_lon is None:
                    continue

                open_flag, open_label, is_24x7 = evaluate_osm_opening_hours(tags, now=dt)
                if open_flag is False:
                    continue  # Exclude facilities known to be closed right now

                seen_names.add(norm_name)
                dist_km, eta_min = compute_live_route_metrics(
                    lat, lon, float(e_lat), float(e_lon), is_night=is_night
                )
                phone = str(tags.get("phone") or tags.get("contact:phone") or "Verify online")
                addr_parts = [tags.get("addr:street"), tags.get("addr:suburb"), tags.get("addr:city")]
                address = ", ".join(str(p) for p in addr_parts if p)

                parsed.append(
                    {
                        "hospital_id": f"OSM_{elem.get('type', 'node')}_{elem.get('id', '')}",
                        "hospital_name": name,
                        "facility_type": str(tags.get("amenity", "hospital")),
                        "matched_specialty_code": "ER",
                        "specialist_role": "Hospital Reception / Emergency Desk",
                        "doctor_status": "verify_at_desk",
                        "icu_beds_free": None,
                        "casualty_beds_free": None,
                        "distance_km": dist_km,
                        "eta_minutes": eta_min,
                        "casualty_desk_phone": phone,
                        "address": address,
                        "is_open_24x7": is_24x7,
                        "open_now": open_flag,
                        "open_status_label": open_label,
                        "pmjay_empanelled": False,
                        "google_maps_url": _build_google_maps_url(
                            float(e_lat), float(e_lon), {"latitude": lat, "longitude": lon}
                        ),
                        "verification_source": "OpenStreetMap Overpass Live",
                    }
                )

            if parsed:
                # Prioritize confirmed open hospitals over unlisted-hours ones, then nearest distance
                parsed.sort(key=lambda h: (0 if h["open_now"] is True else 1, h["eta_minutes"], h["distance_km"]))
                top = parsed[:top_k]
                for idx, item in enumerate(top, start=1):
                    item["rank"] = idx
                return top
        return []

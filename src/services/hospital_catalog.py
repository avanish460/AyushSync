"""Varanasi locality coordinates & Non-Ayushman emergency hospital catalog.

Supports:
  1. Mandatory location resolution across Varanasi localities & transit landmarks.
  2. Discovery of open Non-PM-JAY (non-Ayushman Bharat) emergency hospitals within
     10 km so callers can compare closer private/clinic options alongside all
     PM-JAY empanelled hospitals before choosing which facility to call and book.
"""

from __future__ import annotations

from typing import Any, Optional

# Approximate WGS84 coordinates for major Varanasi landmarks and neighborhoods
ORIGIN_LANDMARK_COORDS: dict[str, tuple[float, float]] = {
    "Varanasi_Cantt_Station": (25.3267, 82.9866),
    "Godowlia_Chowk": (25.3089, 83.0085),
    "Lanka_BHU": (25.2746, 82.9994),
    "Sarnath_Chowk": (25.3762, 83.0227),
    "Babatpur_Airport": (25.4508, 82.8594),
    "Ramnagar_Chowk": (25.2712, 83.0298),
    "Sigra_Crossing": (25.3118, 82.9869),
    "Mahmoorganj": (25.3036, 82.9748),
    "Pandeypur_Chowk": (25.3490, 82.9942),
    "Nadesar": (25.3316, 82.9922),
    "Orderly_Bazar": (25.3388, 82.9810),
    "Assi_Ghat": (25.2896, 83.0061),
    "Chowk_Kashi": (25.3137, 83.0110),
    "Lahurabir": (25.3198, 82.9996),
    "Sundarpur": (25.2836, 82.9781),
    "Shivpur": (25.3578, 82.9482),
    "Manduadih": (25.2974, 82.9682),
    "Bhelupur": (25.2981, 82.9958),
}


def resolve_origin_coordinates(
    origin_landmark: Optional[str],
    caller_coordinates: Optional[dict[str, float]] = None,
) -> Optional[tuple[float, float]]:
    """Return `(lat, lon)` from live GPS coordinates or a known Varanasi locality."""
    if (
        caller_coordinates is not None
        and "latitude" in caller_coordinates
        and "longitude" in caller_coordinates
    ):
        return float(caller_coordinates["latitude"]), float(caller_coordinates["longitude"])
    if not origin_landmark:
        return None
    if origin_landmark in ORIGIN_LANDMARK_COORDS:
        return ORIGIN_LANDMARK_COORDS[origin_landmark]
    norm = origin_landmark.strip().lower().replace(" ", "_")
    for key, coords in ORIGIN_LANDMARK_COORDS.items():
        if key.lower() == norm or key.lower() in norm or norm in key.lower():
            return coords
    return None


def format_location_label(
    origin_landmark: Optional[str],
    caller_coordinates: Optional[dict[str, float]] = None,
) -> str:
    if (
        caller_coordinates is not None
        and "latitude" in caller_coordinates
        and "longitude" in caller_coordinates
    ):
        return f"Live GPS ({caller_coordinates['latitude']:.4f}, {caller_coordinates['longitude']:.4f})"
    if not origin_landmark:
        return "Location Required"
    return origin_landmark.replace("_", " ")


# Curated open 24x7 Varanasi facilities that do NOT accept Ayushman Bharat (PM-JAY),
# positioned across neighborhoods so nearby non-PM-JAY options appear when closer than
# empanelled hospitals.
NON_AYUSHMAN_VARANASI_HOSPITALS: list[dict[str, Any]] = [
    {
        "hospital_id": "NON_PMJAY_CANTT_01",
        "hospital_name": "Kashi Cantt Emergency & Critical Care Clinic",
        "facility_type": "private_non_pmjay",
        "pmjay_empanelled": False,
        "emergency_24x7": True,
        "tier_rating": 4.2,
        "address": "Vidyapeeth Road, Near Cantt Railway Station, Varanasi 221002",
        "geo_point": {"latitude": 25.3245, "longitude": 82.9874},
        "specialties": ["ER", "MC", "MG", "ST", "SB", "SN", "SG"],
        "specialist_roles": {
            "MC": "Emergency Cardiologist / Critical Care Physician",
            "ST": "Trauma & Emergency Surgeon",
            "SN": "Neurology / Stroke Duty Physician",
        },
        "default_specialist": "Emergency Duty Physician",
        "casualty_beds_free": 4,
        "icu_beds_free": 2,
        "hdu_beds_free": 3,
        "contact": {
            "casualty_desk_phone": "+91-542-2224108",
            "rmo_emergency_mobile": "+91-9415201108",
            "sip_endpoint": "sip:desk@kashicanttemergency.vns.local",
        },
    },
    {
        "hospital_id": "NON_PMJAY_GODOWLIA_01",
        "hospital_name": "Dashashwamedh Urgent Care & Trauma Centre",
        "facility_type": "private_non_pmjay",
        "pmjay_empanelled": False,
        "emergency_24x7": True,
        "tier_rating": 4.1,
        "address": "Godowlia Crossing, Luxa Road, Varanasi 221001",
        "geo_point": {"latitude": 25.3082, "longitude": 83.0068},
        "specialties": ["ER", "MC", "MG", "ST", "SG", "MP"],
        "specialist_roles": {
            "MC": "Emergency Cardiac Duty Doctor",
            "ST": "Trauma Medical Officer",
        },
        "default_specialist": "Emergency Medical Officer",
        "casualty_beds_free": 3,
        "icu_beds_free": 1,
        "hdu_beds_free": 2,
        "contact": {
            "casualty_desk_phone": "+91-542-2401802",
            "rmo_emergency_mobile": "+91-9415201802",
            "sip_endpoint": "sip:desk@dashashwamedhurgent.vns.local",
        },
    },
    {
        "hospital_id": "NON_PMJAY_LANKA_01",
        "hospital_name": "Sankat Mochan Heart & Emergency Hospital",
        "facility_type": "private_non_pmjay",
        "pmjay_empanelled": False,
        "emergency_24x7": True,
        "tier_rating": 4.3,
        "address": "Lanka Main Road, Near BHU Gate, Varanasi 221005",
        "geo_point": {"latitude": 25.2768, "longitude": 82.9990},
        "specialties": ["ER", "MC", "MG", "ST", "SN", "SG", "SO"],
        "specialist_roles": {
            "MC": "On-Duty Interventional Cardiologist",
            "ST": "Orthopedic & Trauma Specialist",
        },
        "default_specialist": "Emergency Specialist",
        "casualty_beds_free": 5,
        "icu_beds_free": 2,
        "hdu_beds_free": 3,
        "contact": {
            "casualty_desk_phone": "+91-542-2367410",
            "rmo_emergency_mobile": "+91-9415207410",
            "sip_endpoint": "sip:desk@sankatmochanemergency.vns.local",
        },
    },
    {
        "hospital_id": "NON_PMJAY_SIGRA_01",
        "hospital_name": "Sigra Metro Multi-Care Emergency Centre",
        "facility_type": "private_non_pmjay",
        "pmjay_empanelled": False,
        "emergency_24x7": True,
        "tier_rating": 4.3,
        "address": "Rathyatra - Sigra Crossing, Varanasi 221010",
        "geo_point": {"latitude": 25.3112, "longitude": 82.9875},
        "specialties": ["ER", "MC", "MG", "ST", "SN", "SG", "MP", "SO"],
        "specialist_roles": {
            "MC": "Cardiac ICU Specialist",
            "SN": "Neurology Duty Consultant",
        },
        "default_specialist": "24x7 Casualty Consultant",
        "casualty_beds_free": 4,
        "icu_beds_free": 2,
        "hdu_beds_free": 3,
        "contact": {
            "casualty_desk_phone": "+91-542-2229300",
            "rmo_emergency_mobile": "+91-9415209300",
            "sip_endpoint": "sip:desk@sigrametrocare.vns.local",
        },
    },
    {
        "hospital_id": "NON_PMJAY_SARNATH_01",
        "hospital_name": "Sarnath Lifecare 24x7 Emergency Hospital",
        "facility_type": "private_non_pmjay",
        "pmjay_empanelled": False,
        "emergency_24x7": True,
        "tier_rating": 4.0,
        "address": "Ashapur-Sarnath Road, Near Sarnath Crossing, Varanasi 221007",
        "geo_point": {"latitude": 25.3712, "longitude": 83.0188},
        "specialties": ["ER", "MC", "MG", "ST", "SG", "MP"],
        "specialist_roles": {
            "MC": "Emergency Physician (Cardiac Care)",
            "ST": "Acute Trauma Officer",
        },
        "default_specialist": "Emergency Medical Officer",
        "casualty_beds_free": 3,
        "icu_beds_free": 1,
        "hdu_beds_free": 2,
        "contact": {
            "casualty_desk_phone": "+91-542-2595112",
            "rmo_emergency_mobile": "+91-9415205112",
            "sip_endpoint": "sip:desk@sarnathlifecare.vns.local",
        },
    },
    {
        "hospital_id": "NON_PMJAY_RAMNAGAR_01",
        "hospital_name": "Ramnagar Fort Road Emergency Hospital",
        "facility_type": "private_non_pmjay",
        "pmjay_empanelled": False,
        "emergency_24x7": True,
        "tier_rating": 4.0,
        "address": "Ramnagar Chowk, Shastri Bridge Approach, Varanasi 221008",
        "geo_point": {"latitude": 25.2720, "longitude": 83.0272},
        "specialties": ["ER", "MC", "MG", "ST", "SG"],
        "specialist_roles": {},
        "default_specialist": "Emergency Duty Doctor",
        "casualty_beds_free": 3,
        "icu_beds_free": 1,
        "hdu_beds_free": 2,
        "contact": {
            "casualty_desk_phone": "+91-542-2612400",
            "rmo_emergency_mobile": "+91-9415202400",
            "sip_endpoint": "sip:desk@ramnagaremergency.vns.local",
        },
    },
    {
        "hospital_id": "NON_PMJAY_BABATPUR_01",
        "hospital_name": "Pindra Highway Urgent & Trauma Care",
        "facility_type": "private_non_pmjay",
        "pmjay_empanelled": False,
        "emergency_24x7": True,
        "tier_rating": 4.0,
        "address": "NH-31 Airport Link Road, Babatpur, Varanasi 221006",
        "geo_point": {"latitude": 25.4418, "longitude": 82.8715},
        "specialties": ["ER", "MC", "MG", "ST", "SG"],
        "specialist_roles": {},
        "default_specialist": "Highway Trauma & Emergency Officer",
        "casualty_beds_free": 4,
        "icu_beds_free": 1,
        "hdu_beds_free": 2,
        "contact": {
            "casualty_desk_phone": "+91-542-2622911",
            "rmo_emergency_mobile": "+91-9415202911",
            "sip_endpoint": "sip:desk@pindrahighwaycare.vns.local",
        },
    },
]

"""Phase 1: Database Hydration script for AyushSync Google Cloud Firestore.

Hydrates all 7 required collections in Firestore using batched writes (<= 500 ops/batch):
  1. hospitals
  2. duty_rosters
  3. hbp_packages
  4. beneficiaries
  5. routing_matrix
  6. bed_telemetry
  7. telephony_registry

Supports `--dry-run` to validate schemas and emit a local hydrated snapshot without
requiring live GCP credentials, and `--generate-routing` to compute the 6x25 Varanasi
distance/travel-time matrix from grounded coordinates.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
SUPPLEMENTAL_PATH = ROOT_DIR / "data" / "supplemental_seed.json"
HYDRATED_SNAPSHOT_PATH = ROOT_DIR / "data" / "hydrated_firestore_snapshot.json"

MAX_FIRESTORE_BATCH_OPS = 500

SPECIALTY_NAME_TO_CODE = {
    "burns management": "BM",
    "cardiology": "MC",
    "cardio-thoracic & vascular surgery": "SV",
    "emergency": "ER",
    "emergency room packages": "ER",
    "general medicine": "MG",
    "general surgery": "SG",
    "infectious diseases": "ID",
    "interventional neuroradiology": "IN",
    "medical oncology": "MO",
    "mental disorders packages": "MM",
    "neo-natal care packages": "MN",
    "neonatal": "MN",
    "neurosurgery": "SN",
    "obstetrics & gynaecology": "SO",
    "obstetrics & gynecology": "SO",
    "ophthalmology": "SE",
    "oral and maxillofacial surgery": "SM",
    "orthopaedics": "SB",
    "orthopedics": "SB",
    "organ & tissue transplant": "OT",
    "otorhinolaryngology (ent)": "SL",
    "ent": "SL",
    "pediatric medical management": "MP",
    "pediatrics": "MP",
    "pediatric surgery": "SS",
    "plastic & reconstructive surgery": "SP",
    "polytrauma": "ST",
    "radiation oncology": "MR",
    "surgical oncology": "SC",
    "urology": "SU",
    "unspecified surgical": "US",
}

ORIGIN_ALIAS_MAP = {
    "VNS_ORG_01": "Varanasi_Cantt_Station",
    "VNS_ORG_02": "Godowlia_Chowk",
    "VNS_ORG_03": "Lanka_BHU",
    "VNS_ORG_04": "Sarnath_Chowk",
    "VNS_ORG_05": "Babatpur_Airport",
    "VNS_ORG_06": "Ramnagar_Chowk",
}

ROAD_TORTUOSITY_FACTOR = 1.32
PEAK_SPEED_KMPH = 27.6
NIGHT_SPEED_KMPH = 42.0


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in kilometers between two WGS84 coordinates."""
    earth_radius_km = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * earth_radius_km * math.asin(math.sqrt(a))


def generate_routing_matrix(output_path: Path | None = None) -> dict[str, Any]:
    """Generate the 6x25 Varanasi hospital distance and travel-time routing matrix."""
    registry = _load_json(DATA_RAW_DIR / "pmjay_hospital_registry_varanasi.json")
    up_data = _load_json(DATA_RAW_DIR / "up_108_dispatch_endpoints_varanasi.json")

    facilities = registry["facilities"]
    origins = up_data["origin_zones"]
    routes: list[dict[str, Any]] = []

    for org in origins:
        for fac in facilities:
            md = fac["master_data"]
            geo = fac["geospatial_coordinates"]
            straight_km = haversine_km(
                org["lat"], org["lon"], geo["latitude"], geo["longitude"]
            )
            road_km = round(straight_km * ROAD_TORTUOSITY_FACTOR, 2)
            peak_min = max(3, round((road_km / PEAK_SPEED_KMPH) * 60))
            night_min = max(2, round((road_km / NIGHT_SPEED_KMPH) * 60))
            routes.append(
                {
                    "route_id": f"{org['origin_id']}__{md['pmjay_hospital_id']}",
                    "origin_id": org["origin_id"],
                    "origin_alias": ORIGIN_ALIAS_MAP[org["origin_id"]],
                    "origin_name": org["origin_name"],
                    "origin_landmark": org["landmark"],
                    "hospital_id": md["pmjay_hospital_id"],
                    "hospital_name": md["hospital_name"],
                    "straight_line_km": round(straight_km, 2),
                    "road_distance_km": road_km,
                    "peak_travel_time_min": peak_min,
                    "night_travel_time_min": night_min,
                    "google_maps_url": (
                        "https://www.google.com/maps/dir/?api=1"
                        f"&origin={org['lat']},{org['lon']}"
                        f"&destination={geo['latitude']},{geo['longitude']}"
                        "&travelmode=driving"
                    ),
                }
            )

    payload = {
        "matrix_metadata": {
            "region": "Varanasi District, Uttar Pradesh, India",
            "total_origins": len(origins),
            "total_hospitals": len(facilities),
            "total_routes": len(routes),
            "road_tortuosity_factor": ROAD_TORTUOSITY_FACTOR,
        },
        "origins": [
            {**o, "origin_alias": ORIGIN_ALIAS_MAP[o["origin_id"]]} for o in origins
        ],
        "routes": routes,
    }

    target = output_path or (DATA_RAW_DIR / "varanasi_hospital_distance_matrix_routing.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return payload


def _normalize_shift_window(shift_type: str) -> str:
    return "night_20_08" if shift_type.lower().startswith("night") else "day_08_20"


def _derive_tier_rating(fac: dict[str, Any], specialty_count: int) -> float:
    md = fac["master_data"]
    if md["pmjay_hospital_id"] == "HOSP9G13786":
        return 4.9
    if md["pmjay_hospital_id"] in {"HOSP_UP_VNS_009", "HOSP_UP_VNS_010"}:
        return 4.7
    if md["is_public"]:
        return round(min(4.6, 3.8 + 0.08 * specialty_count), 1)
    return round(min(4.6, 3.9 + 0.08 * specialty_count), 1)


def build_collections() -> dict[str, dict[str, dict[str, Any]]]:
    """Load all raw datasets and build normalized documents for the 7 Firestore collections."""
    registry = _load_json(DATA_RAW_DIR / "pmjay_hospital_registry_varanasi.json")
    roster_state = _load_json(DATA_RAW_DIR / "hospital_specialist_shift_roster.json")
    hbp_data = _load_json(DATA_RAW_DIR / "pmjay_hbp22_specialty_symptom_taxonomy.json")
    beneficiaries_data = _load_json(DATA_RAW_DIR / "synthetic_abha_pmjay_beneficiaries.json")
    up_endpoints = _load_json(DATA_RAW_DIR / "up_108_dispatch_endpoints_varanasi.json")
    supplemental = _load_json(SUPPLEMENTAL_PATH)

    routing_path = DATA_RAW_DIR / "varanasi_hospital_distance_matrix_routing.json"
    if not routing_path.exists():
        routing_data = generate_routing_matrix(routing_path)
    else:
        routing_data = _load_json(routing_path)

    # Index roster slots & bed availability from hospital_specialist_shift_roster.json
    roster_docs_by_hosp = {
        doc["pmjay_hospital_id"]: doc for doc in roster_state["documents"]
    }
    gates_by_hosp = {
        g["pmjay_hospital_id"]: g for g in up_endpoints["hospital_emergency_gates"]
    }

    # 1. hospitals & 2. duty_rosters
    hospitals_col: dict[str, dict[str, Any]] = {}
    duty_rosters_col: dict[str, dict[str, Any]] = {}

    for fac in registry["facilities"]:
        md = fac["master_data"]
        hid = md["pmjay_hospital_id"]
        geo = fac["geospatial_coordinates"]
        tel = fac["telephony_directory"]
        roster_doc = roster_docs_by_hosp.get(hid, {})
        gate_info = gates_by_hosp.get(hid, {})

        # Combine specialty codes from roster slots and master_data specialty names
        codes: set[str] = set()
        for slot in roster_doc.get("specialist_roster", []):
            codes.add(slot["hbp22_specialty_code"])
            shift_window = _normalize_shift_window(slot["shift_type"])
            roster_id = slot["roster_slot_id"]
            duty_rosters_col[roster_id] = {
                "roster_id": roster_id,
                "hospital_id": hid,
                "hospital_name": md["hospital_name"],
                "specialty_code": slot["hbp22_specialty_code"],
                "specialist_role": slot["specialist_role"],
                "shift_type": slot["shift_type"],
                "shift_window": shift_window,
                "shift_window_display": slot["shift_window"],
                "availability_status": slot["availability_status"],
                "is_currently_active_shift": slot["is_currently_active_shift"],
                "on_call_backup_phone": tel["rmo_phone"],
                "last_verified_at": roster_doc.get("last_verified_at"),
                "verification_source": slot["verification_source"],
            }

        for sp_name in md.get("specialties", []):
            code = SPECIALTY_NAME_TO_CODE.get(sp_name.strip().lower())
            if code:
                codes.add(code)

        sorted_codes = sorted(codes)
        hospitals_col[hid] = {
            "hospital_id": hid,
            "hospital_name": md["hospital_name"],
            "rohini_code": md["rohini_code"],
            "facility_type": "public_empanelled" if md["is_public"] else "private_empanelled",
            "classification": md["classification"],
            "is_public": md["is_public"],
            "address": md["postal_address"],
            "pincode": md["pincode"],
            "locality": md["locality"],
            "geo_point": {
                "latitude": geo["latitude"],
                "longitude": geo["longitude"],
            },
            "contact": {
                "reception_phone": tel["reception_phone"],
                "casualty_desk_phone": tel["casualty_desk_phone"],
                "rmo_emergency_mobile": tel["rmo_phone"],
                "sip_endpoint": tel["sip_endpoint"],
            },
            "empanelled_specialties": sorted_codes,
            "specialty_labels": md.get("specialties", []),
            "emergency_24x7": md.get("emergency_24x7", True),
            "tier_rating": _derive_tier_rating(fac, len(sorted_codes)),
            "emergency_gate": gate_info,
            "is_active": True,
        }

    # 3. hbp_packages (26 clinical specialties + procedure details)
    hbp_packages_col: dict[str, dict[str, Any]] = {}
    procs_by_code: dict[str, list[dict[str, Any]]] = {}
    for proc in hbp_data.get("sample_verified_procedures", []):
        procs_by_code.setdefault(proc["specialty_code"], []).append(proc)

    global_rules = hbp_data.get("global_preauth_and_pricing_rules", {})
    for sp in hbp_data["clinical_specialty_taxonomy"]:
        code = sp["specialty_code"]
        hbp_packages_col[code] = {
            **sp,
            "procedures": procs_by_code.get(code, []),
            "global_preauth_rules": global_rules,
        }

    # 4. beneficiaries (30 synthetic profiles)
    beneficiaries_col: dict[str, dict[str, Any]] = {}
    for ben in beneficiaries_data["beneficiaries"]:
        beneficiaries_col[ben["beneficiary_id"]] = ben

    # 5. routing_matrix (150 routing vectors: 6 origins x 25 hospitals)
    routing_matrix_col: dict[str, dict[str, Any]] = {}
    for route in routing_data["routes"]:
        routing_matrix_col[route["route_id"]] = route

    # 6. bed_telemetry (25 hospitals merged from supplemental_seed & live snapshot)
    bed_telemetry_col: dict[str, dict[str, Any]] = {}
    for row in supplemental["hospital_bed_capacity_telemetry_matrix"]:
        hid = row["pmjay_hospital_id"]
        live_doc = roster_docs_by_hosp.get(hid, {})
        live_beds = live_doc.get("bed_availability", {})
        bed_telemetry_col[hid] = {
            "hospital_id": hid,
            "hospital_name": row["hospital_name"],
            "casualty_triage_beds": {
                "total": row["emergency_casualty_beds_total"],
                "available": row["emergency_casualty_beds_free"],
            },
            "icu_ventilator_beds": {
                "total": row["icu_ventilator_beds_total"],
                "available": row["icu_ventilator_beds_free"],
                "unit_type": row["icu_unit_type"],
            },
            "hdu_oxygen_beds": {
                "total": row["oxygen_hdu_beds_total"],
                "available": row["oxygen_hdu_beds_free"],
            },
            "oxygen_supported_general_beds": live_beds.get(
                "oxygen_supported_general_beds", {"total": 0, "available": 0}
            ),
            "blood_bank_active": row["blood_bank_active"],
            "o_negative_units": row["o_negative_units"],
            "telemetry_status": row["telemetry_status"],
            "last_telemetry_sync": row["last_updated_ist"],
        }

    # 7. telephony_registry (desk scripts, 108/102/112 dispatch URIs, escalation nodes, origins)
    telephony_registry_col: dict[str, dict[str, Any]] = {}
    for sim in supplemental["outbound_telephony_call_tree_simulation_matrix"]:
        doc_id = sim["call_test_id"]
        telephony_registry_col[doc_id] = {"record_type": "call_simulation_script", **sim}

    for node in supplemental["national_108_emergency_bridge_and_escalation_registry"]:
        doc_id = node["node_id"]
        telephony_registry_col[doc_id] = {"record_type": "escalation_node", **node}

    for ep in up_endpoints["dispatch_endpoints"]:
        doc_id = ep["dispatch_id"]
        telephony_registry_col[doc_id] = {"record_type": "dispatch_endpoint", **ep}

    for org in up_endpoints["origin_zones"]:
        doc_id = org["origin_id"]
        telephony_registry_col[doc_id] = {
            "record_type": "origin_zone",
            "origin_alias": ORIGIN_ALIAS_MAP.get(doc_id),
            **org,
        }

    return {
        "hospitals": hospitals_col,
        "duty_rosters": duty_rosters_col,
        "hbp_packages": hbp_packages_col,
        "beneficiaries": beneficiaries_col,
        "routing_matrix": routing_matrix_col,
        "bed_telemetry": bed_telemetry_col,
        "telephony_registry": telephony_registry_col,
    }


def write_to_firestore(
    collections: dict[str, dict[str, dict[str, Any]]],
    project_id: str | None = None,
    database: str = "(default)",
) -> dict[str, int]:
    """Commit all collection documents to Google Cloud Firestore in batches of <= 500."""
    from google.cloud import firestore  # Imported lazily so --dry-run works without SDK

    client = firestore.Client(project=project_id, database=database)
    counts: dict[str, int] = {}

    batch = client.batch()
    ops_in_batch = 0

    for collection_name, docs in collections.items():
        counts[collection_name] = 0
        col_ref = client.collection(collection_name)
        for doc_id, payload in docs.items():
            doc_ref = col_ref.document(doc_id)
            batch.set(doc_ref, payload, merge=True)
            ops_in_batch += 1
            counts[collection_name] += 1
            if ops_in_batch >= MAX_FIRESTORE_BATCH_OPS:
                batch.commit()
                batch = client.batch()
                ops_in_batch = 0

    if ops_in_batch > 0:
        batch.commit()

    return counts


def write_dry_run_snapshot(
    collections: dict[str, dict[str, dict[str, Any]]],
    snapshot_path: Path = HYDRATED_SNAPSHOT_PATH,
) -> dict[str, int]:
    """Persist hydrated collections to a local JSON snapshot for offline/emulator verification."""
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    with snapshot_path.open("w", encoding="utf-8") as f:
        json.dump(collections, f, indent=2, ensure_ascii=False)
    return {name: len(docs) for name, docs in collections.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Hydrate AyushSync Firestore collections.")
    parser.add_argument(
        "--project",
        default=os.getenv("GCP_PROJECT", "ayushsync-production"),
        help="GCP project ID for Cloud Firestore.",
    )
    parser.add_argument(
        "--database",
        default=os.getenv("FIRESTORE_DB", "(default)"),
        help="Firestore database name.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build collections and save local snapshot without connecting to GCP.",
    )
    parser.add_argument(
        "--generate-routing",
        action="store_true",
        help="Regenerate varanasi_hospital_distance_matrix_routing.json before seeding.",
    )
    args = parser.parse_args()

    if args.generate_routing:
        generate_routing_matrix()

    collections = build_collections()
    if args.dry_run:
        counts = write_dry_run_snapshot(collections)
        print(f"[DRY-RUN] Hydrated snapshot written to {HYDRATED_SNAPSHOT_PATH}")
    else:
        counts = write_to_firestore(
            collections, project_id=args.project, database=args.database
        )
        print(f"[FIRESTORE] Committed hydrated collections to project={args.project}")

    for name, count in counts.items():
        print(f"  - {name}: {count} documents")


if __name__ == "__main__":
    main()

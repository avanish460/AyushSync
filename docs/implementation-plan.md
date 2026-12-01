# AyushSync: Engineering Implementation Plan and Technical Delivery Roadmap for Antigravity

## 1. System Blueprint and Engineering Scope

AyushSync is an autonomous, multimodal voice orchestration platform engineered for the Ayushman Bharat Pradhan Mantri Jan Arogya Yojana (PM-JAY) healthcare network in Varanasi, Uttar Pradesh. The platform directly mitigates a life-threatening failure mode in regional emergency triage: families and Accredited Social Health Activist (ASHA) workers transporting acute patients to empanelled hospitals only to encounter full casualty beds, unavailable operating theatres, or absent medical specialists.

The technical core of AyushSync is its autonomous outbound verification mechanism. Before directing a family to travel, the platform initiates an automated voice call to the casualty reception or Resident Medical Officer (RMO) of the target hospital. It verifies physical bed capacity and specialist availability in real time, handling desk negotiations, failovers, and emergency escalations deterministically.

### Core Engineering Performance Metrics

To satisfy production and hackathon evaluation criteria, the Antigravity engineering team must adhere to five non-negotiable performance thresholds:

*   **First-Audio-Byte Latency**: Strict upper bound of 1.5 seconds from caller utterance completion to incoming agent audio playback.
*   **Acoustic Interruption and Barge-In Turnaround**: Maximum 250 milliseconds from client Voice Activity Detection (VAD) speech registration to audio playback cutoff and server-side queue flushing.
*   **Acoustic Noise Resilience**: Intent extraction accuracy exceeding 94% under 65–70 dB ambient road, auto-rickshaw, and casualty ward background noise.
*   **Outbound Desk Verification Protocol**: Full verification cycle completed within 45 seconds, bound by a deterministic 25-second ring and negotiation timeout per facility.
*   **Unit Operating Economic Ceiling**: Total infrastructure, model inference, and telephony expense capped under ₹5.00 per resolved emergency triage session.

---

## 2. Target Google Cloud Architecture Topology

The production architecture deploys entirely to Google Cloud Platform within the `asia-south1` (Mumbai) region to ensure low network latency and strict adherence to Indian healthcare data locality requirements.

### Tier 1: Audio Edge and Client Layer
*   **Client Runtimes**: Responsive mobile web application (HTML5/WebAssembly) and lightweight Flutter client deployed to ASHA worker Android devices.
*   **Edge Audio Pre-Processing**: Client-side integration of `librnnoise` compiled to WebAssembly. The engine applies an adaptive recurrent neural network filter to suppress stationary and non-stationary ambient noise (auto-rickshaw engine rumble, horns, crowd chatter).
*   **Client Voice Activity Detection (VAD)**: Energy-threshold VAD operating directly on local microphone input buffers to trigger immediate local audio muting during caller interruption.
*   **Transport Protocol**: Full-duplex WebRTC audio streaming delivering 16 kHz mono Opus frames over secure WebSockets (WSS).

### Tier 2: Real-Time Audio Gateway and Orchestration
*   **Container Infrastructure**: Google Cloud Run autoscaling container instances (`ayushsync-core`), configured with 4 vCPU, 8 GB RAM, and a minimum instance floor of 1 to eliminate cold-start latencies.
*   **Session Affinity**: Sticky session routing (`sessionAffinity: true`) ensuring persistent WebRTC and WebSocket state between caller and compute instance.
*   **Bidirectional Gateway Service**: High-concurrency Go proxy handling client connections, terminating WebRTC media, and managing jitter buffers.
*   **Multimodal Inference Engine**: Gemini Live API connected via bidirectional gRPC streaming over HTTP/2. The model ingests raw audio frames and synthesizes conversational audio responses natively without cascading Speech-to-Text (STT) and Text-to-Speech (TTS) pipelines.
*   **Agentic Orchestrator**: Cloud Run Python service implementing the Google Cloud Agent Development Kit (ADK) and LangGraph state machines to enforce deterministic transitions and tool calls.

### Tier 3: Enterprise Grounding and Transactional State
*   **Google Cloud Firestore**: Real-time NoSQL document database hosting hospital empanelment records, specialist duty schedules, real-time bed telemetry counters, and active session tokens.
*   **Vertex AI Search**: Managed vector search datastore indexing the PM-JAY Health Benefit Package (HBP 2.2) clinical taxonomy, symptom-to-package classification rules, and pre-authorization documentation guidelines.
*   **Cloud Pub/Sub & Cloud Tasks**: Asynchronous message queues managing outbound telephony dispatch, webhook callbacks, and audit logging.

### Tier 4: External Telephony and Emergency Interconnect
*   **Programmable SIP Trunking**: Outbound voice telephony managed via Exotel / Twilio SIP interconnects for autonomous calls to hospital desks.
*   **National 108 Emergency Bridge**: SIP conference bridge supporting instant warm transfers to the Uttar Pradesh 108 Emergency Ambulance Dispatch CAD system.
*   **Transactional Messaging**: WhatsApp Business Platform and SMS gateways dispatching digital pre-authorization tokens, hospital gate passes, and navigation links.

---

## 3. Data Asset Ingestion and Storage Schemas

Antigravity must ingest, validate, and index seven datasets across Firestore, Vertex AI Search, and Cloud Storage.

### Data Ingestion Mapping

| Dataset Identifier | Records & Scope | Target Destination | Primary Indexing Keys |
| :--- | :--- | :--- | :--- |
| `pmjay_hospital_registry_varanasi` | 25 empanelled facilities (8 public, 17 private) | Firestore collection `hospitals` | `hospital_id` (`HOSP9G13786` to `HOSP_UP_VNS_025`), `rohini_code` |
| `hospital_specialist_shift_roster` | 25 facilities, Day (08:00–20:00) & Night (20:00–08:00) shifts | Firestore collection `duty_rosters` | Composite: `hospital_id` + `specialty_code` + `shift_window` |
| `pmjay_hbp22_specialty_symptom_taxonomy` | 26 clinical specialty categories | Vertex AI Search `pmjay_hbp22_datastore` | `specialty_code` (e.g., `MC`, `BM`, `SV`, `ER`, `SG`), symptom embeddings |
| `synthetic_abha_pmjay_beneficiaries` | 30 synthetic beneficiary profiles | Firestore collection `beneficiaries` | `abha_id`, `pmjay_card_id` |
| `varanasi_hospital_distance_matrix_routing` | 150 routing vectors (6 origins × 25 hospitals) | Firestore collection `routing_matrix` | Composite: `origin_id` + `hospital_id` |
| `hinglish_triage_voice_benchmark_corpus` | 20 audio evaluation prompts (`VT_001`–`VT_020`) | Cloud Storage `gs://ayushsync-benchmarks/` | `prompt_id`, noise level, expected specialty |
| `ayushsync-supplemental-prototype-data` | Bed telemetry, outbound telephony scripts, 108 endpoints | Firestore collections `bed_telemetry`, `telephony_mocks`, `escalation_endpoints` | `hospital_id`, `endpoint_id`, `scenario_id` |

### Database Document Schemas

#### Firestore Collection: `hospitals/{hospital_id}`
```json
{
  "hospital_id": "HOSP9G13786",
  "hospital_name": "Apex Hospital",
  "rohini_code": "892301",
  "facility_type": "private_empanelled",
  "address": "D.L.W. Hydel Road, Varanasi, UP 221004",
  "geo_point": {
    "latitude": 25.2894,
    "longitude": 82.9612
  },
  "contact": {
    "casualty_desk_phone": "+915422317001",
    "rmo_emergency_mobile": "+919839011223",
    "sip_endpoint": "sip:desk_apex@telephony.ayushsync.internal"
  },
  "empanelled_specialties": ["MC", "SV", "ER", "SG", "BM"],
  "tier_rating": 4.6,
  "is_active": true
}
```

#### Firestore Collection: `duty_rosters/{roster_id}`
```json
{
  "roster_id": "ROST_APEX_MC_NIGHT_01",
  "hospital_id": "HOSP9G13786",
  "specialty_code": "MC",
  "specialist_role": "Interventional Cardiologist",
  "practitioner_name": "Dr. R. K. Mishra",
  "shift_window": "night_20_08",
  "shift_start": "2026-11-30T20:00:00+05:30",
  "shift_end": "2026-12-01T08:00:00+05:30",
  "availability_status": "on_duty",
  "on_call_backup_phone": "+919415023456",
  "last_verified_at": "2026-11-30T19:30:00+05:30"
}
```

#### Firestore Collection: `bed_telemetry/{hospital_id}`
```json
{
  "hospital_id": "HOSP9G13786",
  "casualty_triage_beds": {
    "total": 12,
    "available": 3
  },
  "icu_ventilator_beds": {
    "total": 8,
    "available": 2
  },
  "hdu_oxygen_beds": {
    "total": 20,
    "available": 6
  },
  "blood_bank_units": {
    "O_positive": 8,
    "A_positive": 4,
    "B_positive": 12,
    "AB_positive": 2,
    "O_negative": 1
  },
  "last_telemetry_sync": "2026-11-30T20:15:00+05:30"
}
```

---

## 4. Phase-by-Phase Development Sprints

The implementation is organised into five sequential four-day sprints, executing from environment setup through final performance benchmarking.

### Sprint 0: Environment Provisioning, Data Pipelines, and Ingestion (Days 1–4)
*   **Cloud Project Provisioning**: Initialize GCP project `ayushsync-production`, establish IAM service accounts, and configure permissions (`roles/datastore.user`, `roles/aiplatform.user`, `roles/run.admin`).
*   **Data Ingestion Scripts**: Execute Python transformation jobs to populate Firestore collections (`hospitals`, `duty_rosters`, `beneficiaries`, `routing_matrix`, `bed_telemetry`, `escalation_endpoints`).
*   **Firestore Index Creation**: Build composite query indexes for rapid filtering:
    *   `duty_rosters`: `(hospital_id ASC, specialty_code ASC, shift_window ASC, availability_status ASC)`
    *   `routing_matrix`: `(origin_id ASC, road_distance_km ASC)`
*   **Vector Search Configuration**: Upload `pmjay_hbp22_specialty_symptom_taxonomy` to Vertex AI Search, configuring semantic embeddings with `text-embedding-004` across Hindi, Hinglish, and English distress tokens.

### Sprint 1: Audio Edge Gateway, Noise Suppression, and Gemini Live (Days 5–8)
*   **WebRTC Audio Proxy**: Deploy Go WebSocket gateway to Cloud Run to terminate client media streams and manage jitter buffers.
*   **RNNoise WebAssembly Integration**: Embed the noise-cancellation module into the mobile client build to filter vehicle rumble, street horns, and crowd noise.
*   **Gemini Live Streaming Pipeline**: Establish bidirectional gRPC connections between Cloud Run and Gemini Live Multimodal API using native audio input and output configurations.
*   **Edge Barge-In Implementation**: Configure the client Voice Activity Detection module to transmit a lightweight JSON interruption frame upon speech registration, immediately clearing local playback buffers and terminating server audio egress.

### Sprint 2: 4-Agent Pipeline and Interface Contracts (Days 9–12)
*   **Agent 1 (Inbound Triage & Entity Extractor)**: Implement prompt schemas to classify chief complaints, extract 14-digit ABHA numbers, and assess urgency in colloquial Hindi/Hinglish.
*   **Agent 2 (Clinical & Roster Search Engine)**: Implement tool execution mapping symptoms to HBP 2.2 specialty codes, querying Firestore for verified active rosters, and generating ranked top-3 hospital options.
*   **Conversational Guardrail Implementation**: Enforce spoken caller confirmation before triggering outbound phone calls.
*   **Session Resiliency Management**: Store session context tokens in Firestore to enable state recovery if a mobile connection drops in transit.

### Sprint 3: Autonomous Outbound Telephony and Emergency 108 Bridge (Days 13–16)
*   **Agent 3 (Outbound Desk Verification)**: Implement programmable SIP dialer connecting Cloud Run to Exotel/Twilio to place automated voice calls to hospital casualty lines.
*   **Deterministic Timeout Engine**: Enforce a strict 25-second ring and negotiation timer; automatically cycle to the secondary hospital upon timeout or bed rejection.
*   **Asynchronous WhatsApp/SMS Alerts**: Trigger backup alerts to hospital RMOs during telephone timeouts.
*   **National 108 Escalation Bridge**: Build SIP conference warm-transfer service for immediate routing of critical emergencies (cardiac arrest, severe trauma, neonatal asphyxia) to 108 dispatch.

### Sprint 4: Performance Profiling, Audio Stress Testing, and Final Delivery (Days 17–20)
*   **Corpus Evaluation**: Execute automated test runs across all 20 scenarios in `hinglish_triage_voice_benchmark_corpus`.
*   **Acoustic Stress Testing**: Evaluate speech comprehension under simulated 65–70 dB background noise files.
*   **Latency Waterfall Profiling**: Verify that first-audio-byte response latency remains under 1.5 seconds across all pipeline turns.
*   **Live Telemetry Badge**: Implement a real-time status overlay in the demonstration UI displaying active latency, agent state transitions, and outbound call telemetry.

---

## 5. Multi-Agent Pipeline and Interface Contracts

The platform coordinates four specialized agents managed by the Google Cloud Agent Development Kit (ADK) state machine.

### Agent State Transition Sequence

```
1. CALL_START -> Audio edge connects, session initialized.
2. TRIAGE_EVALUATION -> Agent 1 processes voice stream, extracts symptoms and ABHA ID.
   * If life-threatening trauma -> Escalate directly to EMERGENCY_108_BRIDGE.
   * If standard urgent complaint -> Transition to ROSTER_CAPACITY_QUERY.
3. ROSTER_CAPACITY_QUERY -> Agent 2 executes vector search & Firestore lookup.
   * Top-3 ranked facilities generated based on travel time and specialist on duty.
4. SPOKEN_CONFIRMATION -> Agent 1 reads back primary facility to user; confirms approval.
5. OUTBOUND_VERIFICATION -> Agent 3 dials hospital casualty desk via SIP.
   * If confirmed -> Transition to HANDOVER_PREAUTH.
   * If rejected or 25-second timeout -> Loop to OUTBOUND_VERIFICATION for Hospital #2.
   * If all 3 facilities fail -> Escalate to DISTRICT_CONTROL_ROOM.
6. HANDOVER_PREAUTH -> Agent 4 generates reservation token, pushes SMS route guide, confirms to user.
```

### Tool Calling JSON Schemas

#### Tool 1: `query_empanelled_hospitals`
Executed by Agent 2 to filter and rank nearby medical centers.

```json
{
  "name": "query_empanelled_hospitals",
  "description": "Searches PM-JAY empanelled facilities in Varanasi with verified specialists and active bed capacity matching clinical symptoms.",
  "parameters": {
    "type": "object",
    "properties": {
      "specialty_code": {
        "type": "string",
        "description": "PM-JAY HBP 2.2 specialty code (e.g., 'MC', 'BM', 'SV', 'ER', 'SG')"
      },
      "origin_landmark": {
        "type": "string",
        "enum": [
          "Varanasi_Cantt_Station",
          "Godowlia_Chowk",
          "Lanka_BHU",
          "Sarnath_Chowk",
          "Babatpur_Airport",
          "Ramnagar_Chowk"
        ],
        "description": "Nearest reference landmark of the patient for road routing calculations."
      },
      "requires_icu": {
        "type": "boolean",
        "description": "Set to true if patient condition mandates an ICU ventilator bed."
      },
      "current_shift": {
        "type": "string",
        "enum": ["day_08_20", "night_20_08"],
        "description": "Active operational shift window based on Indian Standard Time."
      }
    },
    "required": ["specialty_code", "origin_landmark", "requires_icu", "current_shift"]
  }
}
```

#### Tool 2: `initiate_outbound_desk_call`
Executed by Agent 3 to dial a hospital casualty desk.

```json
{
  "name": "initiate_outbound_desk_call",
  "description": "Initiates an automated outbound SIP voice call to the hospital casualty desk or on-call RMO to verify bed and specialist readiness.",
  "parameters": {
    "type": "object",
    "properties": {
      "hospital_id": {
        "type": "string",
        "description": "Unique PM-JAY institutional identifier (e.g., 'HOSP9G13786')."
      },
      "patient_chief_complaint": {
        "type": "string",
        "description": "Clinical summary of symptoms to communicate to casualty staff."
      },
      "specialist_role_required": {
        "type": "string",
        "description": "Medical specialty role required immediately upon arrival."
      },
      "bed_type_required": {
        "type": "string",
        "enum": ["casualty_triage", "icu_ventilator", "hdu_oxygen"],
        "description": "Category of bed required."
      },
      "timeout_seconds": {
        "type": "integer",
        "default": 25,
        "description": "Maximum call duration before triggering automatic failover."
      }
    },
    "required": ["hospital_id", "patient_chief_complaint", "specialist_role_required", "bed_type_required"]
  }
}
```

#### Tool 3: `escalate_108_emergency`
Executed by the safety guardrail engine to bridge acute callers to national emergency services.

```json
{
  "name": "escalate_108_emergency",
  "description": "Initiates an immediate SIP conference warm-transfer to the National 108 Emergency Ambulance Dispatch Service.",
  "parameters": {
    "type": "object",
    "properties": {
      "caller_phone": {
        "type": "string",
        "description": "Mobile number of the caller or field ASHA worker."
      },
      "current_location_landmark": {
        "type": "string",
        "description": "Current landmark or geographic coordinates of the emergency."
      },
      "clinical_distress_summary": {
        "type": "string",
        "description": "Extracted clinical summary indicating life-threatening emergency."
      },
      "triage_urgency_level": {
        "type": "string",
        "enum": ["CRITICAL_TRAUMA", "CARDIAC_ARREST", "NEONATAL_CRISIS", "RESPIRATORY_FAILURE"]
      }
    },
    "required": ["caller_phone", "current_location_landmark", "clinical_distress_summary", "triage_urgency_level"]
  }
}
```

---

## 6. Outbound Telephony and Emergency Failover Protocols

The outbound telephony layer handles real-time hospital communications while managing network delays and unavailable lines.

### Casualty Desk Telephony Script and Decision Logic
When Agent 3 dials a facility (for example, Apex Hospital, `HOSP9G13786`), the outbound telephony engine executes the following automated dialogue in Hindi:

1.  **Automated Spoken Salutation**:
    > *"Namaskar, AyushSync Ayushman Control Desk se emergency verification call hai. Ek 58 varshiya male patient acute chest pain ke sath Lanka Chowk se transit mein hain. Agle 30 minute ke liye emergency casualty bed aur on-duty cardiologist available hain? Kripya confirm karein."*
2.  **Desk Acoustic Parsing**:
    *   **Positive Confirmation ("Haan, available hai / Doctor on duty hain")**: The state machine registers `VERIFIED_CONFIRMED`. It locks the bed counter in Firestore, terminates the outbound call, and directs Agent 4 to deliver pre-authorization codes and routing instructions.
    *   **Negative Confirmation ("Nahi, bed full hai / Doctor surgery mein hain")**: The state machine registers `CAPACITY_REJECTED`. The system immediately dials the secondary facility (Heritage Hospitals, `HOSP9G14205`) without requiring user intervention.
    *   **Unanswered Line / Busy Tone (>25 Seconds)**: The call manager drops the SIP session, issues a background WhatsApp emergency alert to the facility RMO (`+919839011223`), and immediately initiates an outbound call to the secondary facility.

### Emergency 108 Ambulance Escalation
For life-threatening scenarios (such as sudden collapse, severe head trauma, or acute neonatal respiratory failure):

1.  **Conversational Interruption**: The agent interrupts standard intake and advises the caller:
    > *"Yeh gambhir aapatkaal hai. Main turant aapki call National 108 Ambulance Dispatcher ko connect kar raha hoon. Kripya line par bane rahein."*
2.  **SIP Conference Bridge**: The orchestrator bridges the caller into an outbound SIP trunk connected to the Varanasi 108 emergency dispatch endpoint (`sip:vns_dispatch@108.up.gov.in`).
3.  **Computer-Aided Dispatch (CAD) Payload**: Simultaneously, a webhook transmits caller telephone, landmark location, and extracted symptoms to the 108 district dispatch dashboard.
4.  **Operator Handover**: Once the human 108 operator answers, the system plays an automated 5-second clinical briefing before dropping off the bridge, leaving caller and dispatcher connected.

---

## 7. Low-Latency Pipeline and Noisy Barge-In Architecture

Maintaining conversational fluency in transit requires aggressive latency management and continuous audio pre-processing.

### End-to-End Latency Waterfall Budget

```
1. Caller Completes Utterance               [0 ms]
2. Client Edge VAD & RNNoise Filter Applied [120 ms]
3. WebSocket Network Transit to Cloud Run   [200 ms]
4. Gemini Live Native Intent Comprehension  [550 ms]
5. ADK Tool Execution (Firestore / Search)  [850 ms]
6. Gemini Live First Audio Chunk Synthesis  [1150 ms]
7. WebSocket Audio Frame Egress to Client   [1300 ms]
8. First Audio Byte Plays in Caller Speaker [1380 ms]
```

Total processing turnaround is maintained at approximately 1380 milliseconds, well below the 1500-millisecond ceiling.

### Edge Interruption and Barge-In Mechanics
When a caller interrupts agent audio playback (for example, stating *"Ruko, pehle wale hospital mein ventilator hai kya?"*):

1.  **Local Energy Detection**: Client-side VAD detects incoming acoustic energy above -28 dBFS sustained for over 80 milliseconds during active playback.
2.  **Instant Speaker Mute**: The client application immediately cuts local speaker output and clears its audio ring buffer.
3.  **Control Packet Emission**: The client transmits an upstream control packet across the WebSocket connection:
    ```json
    {
      "type": "control",
      "action": "barge_in",
      "session_id": "sess_vns_8912",
      "timestamp_ms": 1732962450120
    }
    ```
4.  **Server Queue Flush**: Cloud Run signals the Gemini Live bidirectional stream to cancel active synthesis and flushes pending downstream audio buffers.
5.  **Turn Re-orientation**: Gemini Live ingests the caller's interruption utterance directly, synthesizing an immediate contextual response. Total barge-in turnaround is achieved in under 250 milliseconds.

---

## 8. Deployment Infrastructure, Security, and Unit Economics

### Container Packaging (`Dockerfile`)

```dockerfile
FROM golang:1.22-bullseye AS go-builder
WORKDIR /app
COPY gateway/ .
RUN CGO_ENABLED=1 go build -o webrtc-gateway main.go

FROM python:3.12-slim-bullseye
ENV PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libopus0 \
    libopus-dev \
    libasound2 \
    ca-certificates \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --from=go-builder /app/webrtc-gateway /usr/local/bin/webrtc-gateway
COPY orchestrator/ /app/orchestrator/

EXPOSE 8080
CMD ["sh", "-c", "/usr/local/bin/webrtc-gateway & python3 /app/orchestrator/main.py"]
```

### Python Dependencies (`requirements.txt`)
```
google-cloud-aiplatform>=1.45.0
google-cloud-firestore>=2.14.0
google-cloud-pubsub>=2.19.0
google-cloud-tasks>=2.16.0
fastapi>=0.110.0
uvicorn[standard]>=0.28.0
webrtc-audio-processing>=0.1.3
pydantic>=2.6.0
httpx>=0.27.0
```

### Google Cloud CLI Deployment Commands

```bash
# Authenticate and set target project
gcloud config set project ayushsync-production
gcloud config set run/region asia-south1

# Provision Artifact Registry repository
gcloud artifacts repositories create ayushsync-docker-repo \
    --repository-format=docker \
    --location=asia-south1 \
    --description="Production containers for AyushSync voice services"

# Build and submit container image
gcloud builds submit --tag asia-south1-docker.pkg.dev/ayushsync-production/ayushsync-docker-repo/ayushsync-core:v1.0.0

# Deploy Core Service to Cloud Run with Session Affinity
gcloud run deploy ayushsync-core \
    --image=asia-south1-docker.pkg.dev/ayushsync-production/ayushsync-docker-repo/ayushsync-core:v1.0.0 \
    --platform=managed \
    --region=asia-south1 \
    --cpu=4 \
    --memory=8Gi \
    --concurrency=80 \
    --min-instances=1 \
    --max-instances=20 \
    --session-affinity \
    --set-env-vars="GCP_PROJECT=ayushsync-production,FIRESTORE_DB=(default),VERTEX_SEARCH_LOCATION=global" \
    --allow-unauthenticated
```

### Healthcare Privacy and ABHA Compliance Standards
*   **Ephemeral Audio Processing**: Voice streams are processed in transient container memory. No caller or hospital audio recordings are written to persistent disk or storage buckets.
*   **Personally Identifiable Information Redaction**: 14-digit ABHA numbers and Golden Card identifiers are masked in application logs (e.g., `91-XXXX-XXXX-8921`).
*   **Encrypted Media Transport**: All WebRTC traffic is secured via Secure Real-time Transport Protocol (SRTP); API endpoints and WebSocket channels mandate TLS 1.3.
*   **Data Residency**: All Firestore instances, Cloud Run containers, and Vertex AI Search datastores are strictly constrained to Google Cloud's `asia-south1` (Mumbai) region.

### Unit Economics per Resolved Emergency Triage Session

| System Component | Usage Profile (Average 90-Second Session) | Cost (USD) | Cost (INR) |
| :--- | :--- | :--- | :--- |
| **Gemini Live Multimodal API** | 1.5 minutes native audio streaming input and output | \$0.028 | ₹2.35 |
| **GCP Cloud Run Compute** | 4 vCPU × 8 GB instance (shared concurrency of 80) | \$0.004 | ₹0.34 |
| **Firestore & Vertex AI Search** | 12 document reads, 1 vector query execution | \$0.002 | ₹0.17 |
| **Outbound SIP Telephony (Exotel)** | 1 automated desk verification call (40 seconds average) | \$0.016 | ₹1.34 |
| **Transactional SMS / WhatsApp** | 1 digital pre-authorization token and routing payload | \$0.003 | ₹0.25 |
| **Total Operating Cost per Call** | **Fully verified emergency hospital triage and booking** | **\$0.053** | **₹4.45** |

The operating model demonstrates that AyushSync achieves a per-session cost of ₹4.45, comfortably within the target ₹4.50 ceiling while delivering real-time, verified bed routing for emergency patients.

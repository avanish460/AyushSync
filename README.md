# AyushSync

Autonomous Hindi/Hinglish emergency voice triage, hospital bed verification, and PM-JAY (Ayushman Bharat) pre-authorization orchestrator for Varanasi, Uttar Pradesh.

AyushSync connects callers directly to the Gemini Live Multimodal API for low-latency bidirectional audio streaming, filters road/transit noise at the audio edge, classifies colloquial Hindi/Hinglish symptoms against PM-JAY HBP 2.2 clinical specialties, queries real-time Varanasi hospital rosters and bed telemetry in Cloud Firestore, verifies bed and specialist readiness via automated outbound casualty desk calls (with 25-second failover and National 108 warm-transfer escalation), and dispatches pre-authorization tokens with Google Maps emergency gate navigation over WhatsApp and SMS.

---

## Performance & SLA Targets

| Metric | Target / Ceiling |
| :--- | :--- |
| **First-Audio-Byte Latency** | `< 1,500 ms` (target `~960–1,100 ms`) |
| **Acoustic Barge-In Cutoff** | `< 250 ms` total (`< 50 ms` local playback mute) |
| **Intent / Specialty Accuracy** | `>= 95%` across benchmark corpus (`> 94%` under 65–70 dB noise) |
| **Noise Conditioning** | `85 Hz – 7,500 Hz` bandpass + RNNoise-compatible suppressor (`> 18 dB` SNR) |
| **Outbound Desk Failover** | `25s` timeout per facility; `< 45s` total verification cycle |
| **Unit Economics** | `< ₹5.00` per resolved session (baseline `₹4.45`) |

---

## Architecture & Multi-Agent Pipeline

AyushSync enforces direct audio-to-audio streaming via `GeminiLiveClient` (no `STT -> LLM -> TTS` cascading) paired with a deterministic LangGraph state machine (`AyushSyncOrchestrator`):

1. **Edge Audio & VAD (`src/audio_edge/`)**
   - `AudioNoiseFilter`: Stateful `85 Hz – 7,500 Hz` Butterworth bandpass filter + spectral/harmonic noise suppression for auto-rickshaw, traffic horn, and casualty ward ambient noise.
   - `VADBargeInDetector`: 20 ms frame energy VAD (`RMS > 0.035` for 3 consecutive frames) emitting `barge_in` (`is_interruption=true`) to mute playback and flush server egress buffers.
2. **Gemini Live Orchestrator (`src/live_orchestrator/`)**
   - `GeminiLiveClient`: Bidirectional Gemini Live (`gemini-2.0-flash-exp`) client with tool declarations (`query_empanelled_hospitals`, `query_specialist_roster`, `initiate_outbound_desk_call`, `escalate_108_emergency`).
   - `SessionManager`: FastAPI WebSocket gateway (`/ws/voice-triage`) with a 40 ms jitter buffer (`JitterBuffer`).
   - `LatencyTracker` & `SessionCostLedger`: Turn-by-turn waterfall latency and per-call INR cost telemetry.
3. **4-Agent ADK Pipeline (`src/adk_agents/`)**
   - **Agent 1 (`agent1_triage.py`)**: Hinglish distress extractor, 14-digit ABHA parser, Varanasi landmark resolver, and immediate `CRITICAL` trauma/108 detector.
   - **Agent 2 (`agent2_roster_matcher.py`)**: Queries `hospitals`, `duty_rosters` (`day_08_20` / `night_20_08`), `bed_telemetry`, and `routing_matrix` to rank the top 3 facilities.
   - **Agent 3 (`agent3_outbound_desk.py`)**: Enforces the verbal safety read-back guardrail (`SPOKEN_CONFIRMATION`), initiates outbound SIP desk verification calls with a strict 25s timeout, alerts RMOs on timeout, and fails over to Hospital #2/#3 or District CMO (`DISTRICT_CONTROL_ROOM`).
   - **Agent 4 (`agent4_preauth_handover.py`)**: Atomically decrements bed capacity in Firestore, generates a `#PMJ-VNS-*` pre-authorization token, and dispatches WhatsApp/SMS route guidance.
   - **National 108 Bridge (`emergency_bridge.py`)**: Triggers warm SIP conference transfer and CAD dispatch payload to UP 108 / 102 EMRI endpoints on critical trauma or neonatal crisis.

---

## Repository Structure

```text
AyushSync/
├── .antigravity/rules            # Engineering & clinical grounding rules
├── data/
│   ├── raw/                      # Varanasi PM-JAY hospitals, rosters, HBP 2.2, ABHA, routing, benchmark corpus
│   ├── supplemental_seed.json    # Bed telemetry, desk simulation scripts, 108 escalation nodes
│   └── hydrated_firestore_snapshot.json
├── docs/
│   ├── architecture-trd.md       # Technical Requirements Document
│   ├── implementation-plan.md    # 5-Sprint implementation plan & schemas
│   └── instruction.md            # Master engineering playbook
├── scripts/
│   ├── seed_firestore.py         # Hydrates all 7 Firestore collections (supports --dry-run)
│   └── run_benchmark_eval.py     # 20-prompt Hinglish triage, acoustic, failover & cost benchmark
├── src/
│   ├── audio_edge/               # noise_filter.py, vad_bargein.py
│   ├── live_orchestrator/        # gemini_live_client.py, session_manager.py, latency_tracker.py
│   ├── adk_agents/               # agent1–4, emergency_bridge.py, state_machine.py
│   └── services/                 # firestore_service.py, vertex_search_service.py, messaging_service.py
├── terraform/                    # GCP Cloud Run, Firestore, Secret Manager, Artifact Registry IaC
├── tests/
│   └── test_ayushsync_e2e.py     # End-to-end tests across Phases 1–6
├── Dockerfile
├── deploy.sh
├── firestore.indexes.json
├── main.py                       # FastAPI & WebSocket entrypoint
└── requirements.txt
```

---

## Local Setup & Running Locally

### Prerequisites
- Python `3.12+` (tested locally on Python `3.14.3` in `.venv`)

### 1. Create Virtual Environment & Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Hydrate Local Firestore Snapshot (Dry-Run)
Generate and validate all 7 collections (`hospitals`, `duty_rosters`, `hbp_packages`, `beneficiaries`, `routing_matrix`, `bed_telemetry`, `telephony_registry`) into `data/hydrated_firestore_snapshot.json` without needing GCP credentials:
```powershell
python scripts/seed_firestore.py --dry-run
```

### 3. Run the FastAPI Server
When `GOOGLE_APPLICATION_CREDENTIALS` and `FIRESTORE_EMULATOR_HOST` are unset (or `AYUSHSYNC_LOCAL_STORE=true`), `FirestoreService` automatically uses `data/hydrated_firestore_snapshot.json`:
```powershell
uvicorn main:app --host 0.0.0.0 --port 8080 --ws websockets
```

### Environment Variables
| Variable | Default / Purpose |
| :--- | :--- |
| `GCP_PROJECT` | `ayushsync-production` |
| `GCP_REGION` | `asia-south1` |
| `FIRESTORE_DB` | `(default)` |
| `AYUSHSYNC_LOCAL_STORE` | Set `true` to force local JSON snapshot store |
| `GEMINI_API_KEY` | Gemini Live Multimodal API key |
| `GEMINI_LIVE_MODEL` | `gemini-2.0-flash-exp` |
| `VERTEX_SEARCH_DATASTORE_ID` | Optional Vertex AI Discovery Engine datastore ID |
| `VERTEX_SEARCH_LOCATION` | `global` |
| `TELEPHONY_SIP_WEBHOOK` | Optional Twilio/Exotel outbound SIP webhook URL |
| `SIP_108_BRIDGE_WEBHOOK` | Optional UP 108/102 CAD warm-transfer webhook URL |
| `WHATSAPP_TOKEN` / `WHATSAPP_PHONE_ID` | Optional WhatsApp Cloud API credentials |
| `SMS_GATEWAY_URL` | Optional SMS fallback webhook URL |

---

## API & WebSocket Endpoints (`main.py`)

- `GET /health` — Service health, Firestore mode, configured Gemini Live model, and unit cost baseline.
- `POST /api/v1/triage/turn` — Runs the 4-agent LangGraph triage state machine for a caller turn.
- `POST /api/v1/hospitals/query` — Queries ranked PM-JAY facilities by specialty code and origin landmark.
- `POST /api/v1/emergency/108` — Triggers the National 108 emergency bridge escalation.
- `GET /api/v1/sessions/{session_id}/telemetry` — Returns turn-by-turn latency waterfall and cost ledger for a session.
- `WS /ws/voice-triage` and `WS /ws/voice-triage/{session_id}` — Real-time bidirectional voice streaming with 40 ms jitter buffer and `< 250 ms` barge-in flushing.

---

## Testing & Benchmarks

### End-to-End Test Suite
```powershell
python -m pytest -v
```
Covers Firestore hydration counts (25 hospitals, 252 rosters, 26 HBP packages, 30 beneficiaries, 150 routes, 25 bed telemetry docs, 18 telephony records), bandpass + SNR conditioning, VAD barge-in cutoff, verbal read-back guardrail, bed reservation, timeout failover, District CMO escalation, 108 trauma escalation, Cantt override, and FastAPI `/health` + WebSocket barge-in.

### Benchmark Evaluation Harness
```powershell
python scripts/run_benchmark_eval.py
```
Evaluates all 20 prompts (`VT_001`–`VT_020`) in `data/raw/hinglish_triage_voice_benchmark_corpus.json` and verifies all SLA gates:
- Specialty classification accuracy (`>= 95%`)
- Noise resilience across 65–70 dB profiles (`>= 94%` with SNR `> 18 dB`)
- Max barge-in cutoff (`< 250 ms`)
- Avg first-audio latency (`< 1,500 ms`)
- `VT_003` emergency 108 bridge trigger & 25s desk failover to Hospital #2
- Session cost ledger (`< ₹5.00`)

*(Note: Local runs use `FirestoreService(use_local=True)`, deterministic lexical HBP 2.2 matching, synthesized acoustic profiles, simulated SIP call outcomes, and baseline Gemini/transport latency constants.)*

---

## GCP Deployment (`asia-south1`)

### Prerequisites
- [Google Cloud CLI (`gcloud`)](https://cloud.google.com/sdk/docs/install) authenticated (`gcloud auth login` & `gcloud auth application-default login`)
- [Terraform](https://developer.hashicorp.com/terraform/install) `>= 1.6.0` (if provisioning via `terraform/`)
- A billed GCP project (default ID: `ayushsync-production`)

### Option A: Provision Infrastructure with Terraform
`terraform/main.tf` enables required GCP APIs and provisions Artifact Registry (`ayushsync`), Cloud Firestore (Native mode in `asia-south1`), Secret Manager secrets (`ayushsync-gemini-key`, `ayushsync-telephony`, `ayushsync-whatsapp`), the `ayushsync-core-sa` service account, and the `ayushsync-core` Cloud Run v2 service (4 vCPU, 8 GiB RAM, `min_instance_count = 1`, `session_affinity = true`).

1. Build and push the container image first so Cloud Run can pull it:
   ```bash
   gcloud artifacts repositories create ayushsync \
     --repository-format=docker --location=asia-south1 --project="${PROJECT_ID}"
   gcloud builds submit --tag "asia-south1-docker.pkg.dev/${PROJECT_ID}/ayushsync/core:latest" --project="${PROJECT_ID}"
   ```
2. Populate secret versions in Secret Manager (`ayushsync-gemini-key`, `ayushsync-telephony`, `ayushsync-whatsapp`).
3. Apply Terraform:
   ```bash
   cd terraform
   terraform init
   terraform apply -var="project_id=${PROJECT_ID}"
   ```
4. Hydrate live Cloud Firestore and deploy composite indexes (`firestore.indexes.json`):
   ```bash
   python scripts/seed_firestore.py --project "${PROJECT_ID}"
   ```

### Option B: Build & Deploy via `deploy.sh`
If Artifact Registry, Firestore, and Secret Manager secrets already exist:
```bash
chmod +x deploy.sh
./deploy.sh <YOUR_GCP_PROJECT_ID>
```

---

## Documentation
- [Master Engineering Instructions](docs/instruction.md)
- [Technical Requirements Document (TRD)](docs/architecture-trd.md)
- [5-Sprint Implementation Plan](docs/implementation-plan.md)

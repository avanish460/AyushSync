# Master Engineering Instructions for Antigravity: Building AyushSync End-to-End

This document is the master instruction set and developer playbook for building, evaluating, and deploying **AyushSync**—an autonomous emergency voice agent for the Ayushman Bharat (PM-JAY) healthcare network in Varanasi, Uttar Pradesh.

You (Antigravity) will implement the complete backend, multi-agent orchestrator, edge audio pipeline, and GCP deployment manifests according to the exact specifications below.

---

## 1. Project Overview & Performance Ceilings

AyushSync autonomously triages emergency patients using bidirectional voice in Hindi and Hinglish, validates on-duty medical specialists and PM-JAY package codes, places an automated outbound phone call to the hospital emergency desk to confirm physical bed and doctor availability, and issues a verified pre-authorization token before the family departs.

### Non-Negotiable Performance Targets
1. **First-Audio-Byte Latency**: Ceiling of **< 1.500 ms** (Target: 1,100 ms) from user speech completion to incoming agent audio.
2. **Acoustic Barge-In Cutoff**: Maximum **< 250 ms** from caller speech detection to local speaker mute and server playback queue cancellation.
3. **Intent Parsing Accuracy**: **> 94%** under 65–70 dB ambient road and transit noise.
4. **Outbound Desk SLA**: Under 45 seconds total verification cycle; 25-second timeout per hospital before auto-failover.
5. **Unit Economics**: **< ₹5.00** (Target: ₹4.50) total cost per resolved session.

---

## 2. Repository Layout

Structure the repository as follows:

```text
ayushsync/
├── .antigravity/
│   └── rules                                # Global system instructions
├── data/
│   ├── raw/                                 # Notebook datasets
│   │   ├── pmjay_hospital_registry_varanasi.json
│   │   ├── hospital_specialist_shift_roster.json
│   │   ├── pmjay_hbp22_specialty_symptom_taxonomy.json
│   │   ├── synthetic_abha_pmjay_beneficiaries.json
│   │   ├── varanasi_hospital_distance_matrix_routing.json
│   │   └── hinglish_triage_voice_benchmark_corpus.json
│   └── supplemental_seed.json               # Bed telemetry, desk scripts, 108 endpoints
├── docs/
│   ├── architecture-trd.md                  # Complete Technical Requirement Document
│   ├── implementation-plan.md               # 5-Sprint Roadmap & Schemas
│   └── instruction.md                       # This master playbook
├── scripts/
│   ├── seed_firestore.py                    # Database hydration script
│   └── run_benchmark_eval.py                # Automated benchmark evaluation harness
├── src/
│   ├── __init__.py
│   ├── audio_edge/
│   │   ├── __init__.py
│   │   ├── noise_filter.py                  # RNNoise stationary/non-stationary noise filter
│   │   └── vad_bargein.py                   # Energy-based VAD with interruption signaling
│   ├── live_orchestrator/
│   │   ├── __init__.py
│   │   ├── gemini_live_client.py            # Bidirectional audio-to-audio streaming client
│   │   ├── session_manager.py               # WebSocket gateway & jitter buffer
│   │   └── latency_tracker.py               # Turn-by-turn latency waterfall telemetry
│   ├── adk_agents/
│   │   ├── __init__.py
│   │   ├── agent1_triage.py                 # Hinglish distress extractor & emergency detector
│   │   ├── agent2_roster_matcher.py         # Firestore roster query & hospital ranker
│   │   ├── agent3_outbound_desk.py          # Automated SIP desk telephony with failover
│   │   ├── agent4_preauth_handover.py       # Pre-auth token generator & route dispatcher
│   │   ├── emergency_bridge.py              # National 108 SIP warm-transfer bridge
│   │   └── state_machine.py                 # Multi-agent state machine orchestrator
│   └── services/
│       ├── __init__.py
│       ├── firestore_service.py             # Firestore client wrapper
│       ├── vertex_search_service.py         # PM-JAY policy RAG retriever
│       └── messaging_service.py             # WhatsApp/SMS dispatch
├── terraform/
│   ├── main.tf                              # Cloud Run, Firestore, Secret Manager
│   ├── variables.tf
│   └── outputs.tf
├── Dockerfile
├── requirements.txt
└── main.py                                  # FastAPI application entrypoint
```

---

## 3. Global Antigravity System Directives (`.antigravity/rules`)

Save this exact directive in `.antigravity/rules`:

```text
You are the principal engineer building AyushSync on Google Cloud Platform.
Rules of Engagement:
1. Grounding: All hospital IDs, specialty codes (BM, MC, SV, ER, SG, etc.), roster shift windows, and transit origins MUST strictly match the Varanasi dataset schemas. Never invent hospital names or telephone numbers.
2. Latency Ceiling: Code must prioritize asynchronous I/O (asyncio, httpx, gRPC). Avoid blocking calls in audio loops.
3. Audio Architecture: Do NOT use STT -> LLM -> TTS cascading. Connect directly to Gemini Live Multimodal API for native bidirectional audio streaming.
4. Barge-In: Inbound audio packets from client VAD marked with `is_interruption=true` must immediately cancel server-side playback buffers and reset speech generation.
5. Error Handling: All hospital desk outbound calls must enforce a 25-second timeout with automated failover to the secondary facility. If life-threatening trauma is detected, immediately trigger the National 108 emergency bridge.
```

---

## 4. Phase-by-Phase Implementation Specifications

### Phase 1: Database Hydration (`scripts/seed_firestore.py`)
Implement the database seed script to populate Google Cloud Firestore:

* **Collections to hydrate**:
  1. `hospitals`: Seed with `pmjay_hospital_registry_varanasi` (25 hospitals, geo-coordinates, casualty numbers, SIP endpoints).
  2. `duty_rosters`: Seed with `hospital_specialist_shift_roster` (Day and Night shift windows, active specialist assignments).
  3. `hbp_packages`: Seed with `pmjay_hbp22_specialty_symptom_taxonomy` (26 clinical specialties, pre-auth rules, emergency auto-approval).
  4. `beneficiaries`: Seed with `synthetic_abha_pmjay_beneficiaries` (ABHA IDs, PM-JAY cards, wallet balances).
  5. `routing_matrix`: Seed with `varanasi_hospital_distance_matrix_routing` (6 origins x 25 hospitals distance and peak/night travel times).
  6. `bed_telemetry`: Seed with `ayushsync-supplemental-prototype-data` (live casualty, ICU ventilator, and HDU oxygen beds).
  7. `telephony_registry`: Seed with outbound casualty desk scripts and 108 dispatch URIs.

* **Execution Requirements**:
  * Use Firestore batched writes (up to 500 operations per batch).
  * Ensure composite indexes are generated for `hospitals` (`is_active` + `empanelled_specialties`) and `duty_rosters` (`hospital_id` + `specialty_code` + `shift_window`).

---

### Phase 2: Edge Audio & Barge-In Pipeline (`src/audio_edge/`)
Implement real-time audio conditioning and interruption detection:

1. **`noise_filter.py`**:
   * Apply client-side bandpass filtering (85 Hz to 7,500 Hz).
   * Integrate RNNoise filter to suppress steady-state transit rumble (auto-rickshaw engine) and intermittent noise (road horns at 65–70 dB).
   * Maintain signal-to-noise ratio (SNR) > 18 dB for downstream Gemini ingestion.

2. **`vad_bargein.py`**:
   * Implement frame-based energy Voice Activity Detection (frame length: 20 ms).
   * Energy threshold: trigger speech start when RMS > 0.035 for 3 consecutive frames.
   * If user speaks while agent is playing audio:
     1. Emit `barge_in` control message to WebSocket server: `{"event": "barge_in", "timestamp_ms": current_time}`.
     2. Mute local audio playback buffer instantly (< 50 ms).
     3. Instruct server to flush active TTS audio queue.

---

### Phase 3: Gemini Live Multimodal Orchestrator (`src/live_orchestrator/`)
Implement the low-latency native audio-to-audio bridge:

1. **`gemini_live_client.py`**:
   * Connect to Gemini Live Multimodal API using bidirectional gRPC/WebSocket stream (`gemini-2.0-flash-exp` or target live endpoint).
   * System Prompt Configuration:
     * Language: Code-switched Hindi-English (Hinglish).
     * Persona: Empathetic, urgent emergency medical triage coordinator in Varanasi.
     * Guardrail: Always conduct verbal safety read-back before placing outbound hospital calls.
   * Tool Definitions: Bind ADK agent tools (`query_specialist_roster`, `initiate_desk_verification_call`, `escalate_to_108_emergency`).

2. **`session_manager.py`**:
   * Handle incoming WebSocket client connections (`/ws/voice-triage`).
   * Manage Opus/PCM audio streaming with jitter buffer (target jitter buffer delay: 40 ms).
   * Forward incoming audio chunks directly to Gemini Live session.
   * Listen for `barge_in` signals: upon receipt, issue cancellation frame to Gemini Live stream and clear egress buffer.

3. **`latency_tracker.py`**:
   * Calculate and log turn-by-turn latency metrics:
     * Edge VAD detection: ~120 ms
     * Transport to Cloud Run: ~45 ms
     * Gemini Live reasoning & first audio packet: ~750 ms
     * Transport to edge & playback onset: ~45 ms
     * **Total First-Audio-Byte Latency: ~960 ms** (< 1,500 ms ceiling).

---

### Phase 4: 4-Agent ADK Pipeline & Emergency Escalation (`src/adk_agents/`)

Implement the multi-agent pipeline using Google Cloud ADK and LangGraph:

1. **`agent1_triage.py` (Voice Orchestrator & Triage)**:
   * Classify colloquial Hindi symptoms to clinical specialties (e.g., *"chhati mein teekha dard"* -> `MC` Cardiology; *"sir par chot, behosh"* -> `ER`/`SV` Neuro-trauma).
   * Detect life-threatening conditions (cardiac arrest, unconsciousness, severe haemorrhage).
   * **Emergency Escalation Trigger**: If trauma severity score is CRITICAL, immediately bypass hospital desk calls and invoke `emergency_bridge.py`.

2. **`agent2_roster_matcher.py` (Clinical & Roster Matching)**:
   * Query `duty_rosters` for active shift specialist (confirm `availability_status == 'on_duty'`).
   * Query `bed_telemetry` for casualty and ICU ventilator bed availability > 0.
   * Calculate travel duration using `routing_matrix` from user's origin.
   * Rank top 3 facilities: `Rank Score = (DriveTime * 0.4) + (ICU_Beds * 0.3) + (TierRating * 0.3)`.

3. **`agent3_outbound_desk.py` (Autonomous Desk Verification)**:
   * Conduct verbal read-back with user before calling (*"Main Heritage Hospital check kar raha hoon. Kya desk ko call karke ICU bed book karoon?"*).
   * Upon user confirmation, initiate outbound SIP phone call to hospital casualty desk via Twilio/Exotel.
   * Deliver autonomous desk verification script:
     *"Namaste, main AyushSync emergency desk se bol raha hoon. PM-JAY patient ke liye 1 ICU bed aur on-duty cardiologist Dr. Sharma ki availability confirm karni hai."*
   * Enforce **25-second countdown timer**. If line is busy or rejected -> transition immediately to Backup Hospital #2.

4. **`agent4_preauth_handover.py` (Pre-Auth Ticket & Handover)**:
   * Generate emergency pre-authorization token (e.g., `#PMJ-VNS-804`).
   * Deduct temporary hold on bed capacity.
   * Dispatch SMS & WhatsApp message with hospital address, RMO contact, and Google Maps transit route.
   * Deliver closing voice confirmation in Hindi to the family.

5. **`emergency_bridge.py` (National 108 Emergency Bridge)**:
   * Initiate warm SIP conference transfer to the Uttar Pradesh 108 Dispatcher CAD endpoint.
   * Push caller GPS coordinates, chief complaint, and preliminary triage classification to the 108 dashboard.

---

### Phase 5: Automated Testing & Evaluation Harness (`scripts/run_benchmark_eval.py`)

Implement the evaluation harness to validate all 20 scenarios from `hinglish_triage_voice_benchmark_corpus.json`:

* **Evaluation Dimensions**:
  1. **Specialty Classification Accuracy**: Target **>= 95%** across all 20 prompts (`VT_001` to `VT_020`).
  2. **Interruption Turnaround**: Inject interruption audio at mid-turn; assert client speaker mute within **250 ms**.
  3. **Noise Resilience**: Mix audio with ambient noise profiles (`auto_rickshaw_68db`, `traffic_horns_70db`, `casualty_ward_65db`); assert transcript accuracy **>= 94%**.
  4. **Emergency Escalation**: Ensure severe prompts (`VT_001` Cardiac, `VT_005` Neuro-trauma) correctly trigger 108 bridge or priority ICU reservation.
  5. **Cost Telemetry**: Output session cost calculation (assert **< ₹5.00** per session).

---

### Phase 6: GCP Deployment & Infrastructure as Code (`terraform/`)

Configure and deploy the production services on Google Cloud:

1. **`terraform/main.tf`**:
   * Region: `asia-south1` (Mumbai).
   * Cloud Run Service: `ayushsync-core`:
     * Container image: `asia-south1-docker.pkg.dev/${PROJECT_ID}/ayushsync/core:latest`
     * CPU: 4 vCPU, Memory: 8 GiB.
     * Scaling: Min instances = 1 (eliminate cold starts), Max instances = 10.
     * Session Affinity: `true` (WebSockets).
   * Secret Manager: Store `GEMINI_API_KEY`, `TELEPHONY_SIP_CREDENTIALS`, and `WHATSAPP_TOKEN`.
   * Firestore Database: Native mode in `asia-south1`.

2. **One-Line Build & Deploy Script**:
   ```bash
   # Build and deploy to Cloud Run
   gcloud builds submit --tag asia-south1-docker.pkg.dev/${PROJECT_ID}/ayushsync/core:latest
   gcloud run deploy ayushsync-core \
       --image asia-south1-docker.pkg.dev/${PROJECT_ID}/ayushsync/core:latest \
       --region asia-south1 \
       --platform managed \
       --min-instances 1 \
       --memory 8Gi \
       --cpu 4 \
       --session-affinity \
       --set-secrets=GEMINI_API_KEY=ayushsync-gemini-key:latest,TELEPHONY_SECRET=ayushsync-telephony:latest \
       --allow-unauthenticated
   ```

---

## 5. Verification Checklist Before Final Pitch

- [ ] All 25 Varanasi hospitals, day/night doctor rosters, and 30 synthetic ABHA records seeded in Firestore.
- [ ] Client VAD barge-in tested with 70 dB traffic noise; playback cuts off in < 250 ms.
- [ ] Gemini Live bidirectional stream demonstrates turn turnaround in < 1.2 seconds.
- [ ] Autonomous desk verification call handles hospital rejection and successfully fails over to Hospital #2 within 30 seconds.
- [ ] Emergency prompt triggers National 108 SIP conference bridge seamlessly.
- [ ] Unit cost ledger confirms ~₹4.50 per resolved triage call.

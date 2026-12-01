# AyushSync: Engineering Architecture and Technical Requirement Document (TRD)

## 1. System Scope, Operational Context, and Engineering Objectives

Emergency patient routing under the Ayushman Bharat Pradhan Mantri Jan Arogya Yojana (PM-JAY) framework routinely encounters severe operational friction. When socio-economically vulnerable families or Accredited Social Health Activist (ASHA) field workers attempt to navigate acute medical crises while in transit, existing systems offer only static English-language portals or unverified web directories. In practice, securing an authorized emergency bed requires families to conduct manual multi-call phone hunting across disparate healthcare facilities, consuming an average of 45 minutes. This delay leads to fatal transit diversions when ambulances arrive at facilities lacking specialist coverage or critical care beds.

AyushSync re-engineers this critical journey into a voice-driven autonomous workflow. The platform ingests real-time, noisy, code-switched Hindi and Hinglish spoken dialogue from mobile devices, validates clinical conditions against active PM-JAY package rules and on-duty specialist rosters, and conducts automated outbound voice verification with hospital admission desks before routing the patient. By verifying clinical capability, specialist presence, and live intensive care capacity prior to physical departure, the system replaces manual search cycles with an end-to-end voice triage completed in under 90 seconds.

The following comparative matrix illustrates the structural shift from manual, directory-based triage to autonomous agentic voice execution:

| Operational Dimension | Legacy Emergency Search Framework | AyushSync Autonomous Voice Architecture |
| :--- | :--- | :--- |
| Primary User Interface | Static text directories in English | Bidirectional conversational voice in Hindi and Hinglish |
| Interaction Modality | Manual multi-step web forms and app search | Hands-free spoken intent with mid-sentence barge-in |
| Specialist Roster Matching | Unverified self-reported hospital profiles | Real-time cross-referencing of active duty hours and PM-JAY codes |
| Critical Care Bed Verification | Post-arrival physical verification at triage desk | Pre-departure autonomous outbound voice confirmation with desk staff |
| Average Resolution Time | Approximately 45 minutes of manual calling | Under 90 seconds end-to-end transaction completion |
| Exception Management | Patient arrives unannounced; turned away at door | Automated real-time failover to verified secondary backup facility |
| First-Go Admission Rate | High baseline rejection and hospital-hopping rate | Measured 65 percent improvement in direct first-arrival admissions |

Achieving this transition requires stringent performance benchmarks. The system is engineered to maintain a response latency ceiling of under 1.5 seconds per conversational turn, attain greater than 94 percent intent parsing accuracy in noisy transit environments, uphold an overall system availability of 99.9 percent service level agreement (SLA), and operate within a sustainable unit economic envelope of ₹4.50 per resolved session.

---

## 2. Technical Architecture and System Component Topology

The system architecture partitions operational responsibilities into four cohesive tiers: an Audio Edge Layer, a Central Voice Orchestration and Reasoning Core, an Enterprise Knowledge Base, and an Outbound Telephony and Dispatch Gateway. Each tier isolates failure domains while maintaining bidirectional data flow across strict API boundaries.

The end-to-end communication sequence across these architectural tiers operates through a deterministic client-to-cloud topology:

1. **Audio Edge Layer**: Captures live mobile microphone input, executes local acoustic filtering, runs client-side voice activity detection (VAD), and transmits Opus-encoded audio over secure WebSockets.
2. **Central Voice Orchestration and Reasoning Core**: Hosted on GCP Cloud Run, this layer establishes a native bidirectional audio stream with the Gemini Live Multimodal API and coordinates agent workflows using the Google Cloud Agent Development Kit (ADK).
3. **Enterprise Knowledge Layer**: Provides grounded validation via Vertex AI Search for PM-JAY policy packages and Cloud Firestore for real-time specialist rosters and baseline bed states.
4. **Outbound Telephony and CRM Layer**: Manages automated outbound desk calls via SIP telephony webhooks, dispatches geolocated routes via Maps integration, and issues pre-authorization booking tickets.

### 2.1 Audio Edge Layer
The audio edge runs as a progressive web application (PWA) and native mobile client deployed to field workers and families. The audio input pipeline must operate reliably within noisy transit environments such as auto-rickshaws, roadside transit points, and ambulance interiors.
* **Acoustic Pre-Processing**: Audio capture utilizes a client-side Web Audio API filter pipeline featuring an adaptive high-pass filter (cutoff frequency at 85 Hz to eliminate engine and road rumble), dynamic spectral noise subtraction, and an automatic gain control stage calibrated for near-field mobile microphones.
* **Client-Side Voice Activity Detection**: A lightweight WebAssembly-based VAD runs directly on the edge thread to distinguish foreground speech from high-decibel environmental background noise (such as ambient traffic horns at 65 to 70 dB). Upon detecting user speech onset, the edge layer immediately fires an interruption flag to truncate inbound audio playback.
* **Audio Streaming Format**: Speech is packaged into 16 kHz, 16-bit mono linear PCM frames or Opus-encoded packets (at 24 kbps) transmitted over low-overhead bidirectional WebSockets directly into the orchestration tier.

### 2.2 Voice Orchestration and Reasoning Core
The core reasoning engine is hosted on Google Cloud Platform (GCP) Cloud Run, providing containerized, horizontally auto-scaling execution that satisfies the platform's 99.9 percent uptime SLA.
* **Gemini Live Multimodal API**: Rather than utilizing a cascaded pipeline (Automated Speech Recognition to Large Language Model to Text-to-Speech), AyushSync establishes a direct, native audio-to-audio streaming session with Gemini Live. This architecture eliminates intermediate serialization boundaries and reduces turn-by-turn processing delays.
* **GCP Agent Development Kit (ADK)**: Serving as the execution middleware, the ADK coordinates tool calls dispatched by Gemini Live, manages state transitions across conversation turns, enforces safety guardrails, and maintains the audit trace log.
* **Session Management**: User sessions are pinned to stateless Cloud Run container instances using Redis Memorystore for ephemeral context cache, enabling millisecond-grade session recovery if a client connection drops during transit.

### 2.3 Enterprise Knowledge and Grounding Layer
The grounding layer maintains real-time hospital operational states and regulatory treatment packages without requiring manual intervention during live triage.
* **Vertex AI Search (PM-JAY Policy RAG)**: Indexes official Ayushman Bharat package definitions, pre-authorization requirements, procedural coverage rules, and empanelment criteria. It performs semantic document retrieval against incoming clinical symptom descriptions.
* **Cloud Firestore (Operational State Store)**: Serves as the low-latency transactional database storing hospital empanelment statuses, department-specific bed configurations (General, High Dependency Unit, and Intensive Care Unit), and attending specialist rosters with verified on-duty time windows.

### 2.4 Outbound Telephony and CRM Integration
* **Telephony Gateway**: A cloud-based SIP trunking interface (leveraging Twilio or Exotel webhooks) receives instructions from the orchestration engine to initiate autonomous outbound calls to hospital landline desks.
* **Dispatch and Messaging Pipelines**: Integrates with Google Maps Distance Matrix API for dynamic travel-time calculations and Google Cloud Tasks to trigger transactional SMS and WhatsApp notifications containing verified admission tokens.

---

## 3. Multi-Agent Workflow Orchestration and State Transitions

System workflows are governed by a specialized 4-Agent Pipeline built on the GCP Agent Development Kit. Each agent operates with scoped permissions, distinct operational goals, and formal handoff criteria.

The following breakdown outlines the functional division of labor and tool dependencies across the agent pipeline:

| Agent Identity | Primary Functional Responsibility | Activation Trigger | Core Input Dependencies | Tool & System Integration |
| :--- | :--- | :--- | :--- | :--- |
| **Voice Orchestrator** | Bidirectional dialogue, Hinglish parsing, and barge-in management | Incoming user audio stream | Raw PCM/Opus audio packets, conversation context | Gemini Live Multimodal API, Client Audio Edge |
| **Clinical & Roster Agent** | PM-JAY package matching and specialist roster validation | Spoken clinical intent extracted by Voice Orchestrator | Patient clinical complaint, geographical coordinates | Vertex AI Search, Cloud Firestore Rosters |
| **Desk Verification Agent** | Autonomous outbound phone call to hospital admission desk | Successful User Read-Back confirmation | Target hospital ID, department requirement, patient token | SIP Telephony API, Cloud Tasks Queue |
| **Exception & Ticket Agent** | Desk denial rerouting, backup selection, and ticket creation | Positive desk authorization or bed denial event | Hospital desk response, secondary facility roster | Pre-Auth Registry, SMS/WhatsApp Gateway |

### 3.1 Five-Step Transactional Execution Flow

The platform executes emergency triage through a five-stage progressive pipeline designed to prevent unverified hospital arrivals while enforcing human consent at critical checkpoints:

1. **Step 1: Spoken Intent Extraction**: The user initiates a voice session (for example, stating *"Papa ko chest pain hai, kaunsa Ayushman hospital abhi open hai?"*). The Voice Orchestrator isolates the clinical complaint (acute cardiac distress), identifies the patient relationship, and captures transit location data.
2. **Step 2: Rule and Specialist Roster Check**: The Clinical & Roster Agent invokes Vertex AI Search to map the condition to PM-JAY Cardiology packages. Simultaneously, it queries Cloud Firestore to filter nearby empanelled hospitals for an on-duty specialist (for example, verifying Dr. Sharma on duty until 11:00 PM) and baseline ICU bed capacity.
3. **Step 3: Transaction Safety Read-Back**: Before initiating any external action, the Voice Orchestrator performs a structured verbal confirmation: *"Main Heritage Heart & Trauma Center check kar raha hoon jahan Dr. Sharma 11 baje tak available hain. Kya main desk ko call karke ICU bed confirm karoon?"* This checkpoint ensures the user approves the hospital target before outbound resources are engaged.
4. **Step 4: Human-in-the-Loop Desk Verification**: Upon user assent, the Desk Verification Agent initiates an autonomous outbound voice call to the target hospital's emergency desk staff. The agent verifies live bed readiness: *"AyushSync desk se bol raha hoon. PM-JAY emergency pre-auth ke liye 1 ICU bed aur Dr. Sharma ki availability confirm karni hai."* Hospital desk staff verbally confirm bed availability and doctor attendance.
5. **Step 5: Ticket Generation and Voice Confirmation**: Once confirmed, the Exception & Ticket Agent logs Pre-Authorization Ticket `#PMJ-804` in the state registry and sends route coordinates to the patient's mobile interface. The Voice Orchestrator concludes the call verbally: *"Aapki admission confirm ho gayi hai Heritage Hospital mein, ticket number PMJ-804 generate kar diya gaya hai."*

### 3.2 State Machine Routing and Automated Fallback Sequence

State progression enforces absolute isolation between verification steps, ensuring that hospital rejections automatically trigger alternative facilities without user burden:

* **State 0 (Idle / Transit Listening)**: Edge client streams ambient audio; WebAssembly VAD waits for conversational threshold trigger.
* **State 1 (Clinical Assessment)**: Condition parsed; PM-JAY package matched; primary facility (Hospital #1) selected with doctor roster verified.
* **State 2 (Consent Barrier)**: System halts outbound calls until explicit verbal read-back confirmation is registered by the caller.
* **State 3 (Desk Verification Dispatch)**: Outbound SIP call initiated to Hospital #1 desk with a 25-second countdown timer.
* **State 4A (Success Path)**: Hospital desk confirms bed readiness; system creates Pre-Authorization Ticket `#PMJ-804`, issues transit coordinates, and confirms completion to the user.
* **State 4B (Exception Path)**: Hospital desk denies bed, landline times out, or ICU beds reach zero. The Exception & Ticket Agent automatically transitions state to select Backup Hospital #2, initiating an immediate secondary outbound desk call without forcing the caller to restart triage.

---

## 4. Edge Audio Processing, Code-Switched Parsing, and Interruption Handling

In acute emergency transit, callers rarely speak in formal, single-language sentences. Callers code-switch rapidly between colloquial Hindi dialects and English terminology while surrounded by severe acoustic noise. Addressing this environment requires tightly integrated edge and model-level mechanisms.

### 4.1 Native Multilingual Streaming and Dialectical Handling
Traditional speech-to-text systems fail on code-switched Hindi-English (Hinglish) because acoustic models force ambiguous phonetic boundaries into standard English or pure Devanagari text. AyushSync bypasses text transcription bottlenecks by utilizing Gemini Live's native audio-to-audio streaming architecture.
* The model ingests raw audio tokens directly, preserving phonetic nuances, prosodic stress, and colloquial emergency vocabulary (such as *"bahut zyada dard"*, *"chhati mein pressure"*, *"saans phool rahi hai"*).
* This direct acoustic representation achieves an intent parsing accuracy exceeding 94 percent under test conditions containing vehicle engine vibration and ambient transit noise.

### 4.2 Mid-Sentence Barge-In and Interruption Mechanics
Field emergencies are inherently non-linear. A caller will interrupt the AI mid-sentence if their transit circumstances change or if they need to clarify a clinical condition. For example, while the agent is reading hospital options, the user may interject: *"Ruko, pehle wale mein cardiologist abhi available hai?"*

The system executes barge-in through a coordinated edge-to-cloud interruption pipeline structured across three distinct runtime steps:

1. **Edge Speech Onset Detection**: As the user speaks, the client-side WebAssembly VAD identifies vocal activity crossing the signal-to-noise ratio threshold (> 15 dB SNR above ambient transit noise).
2. **Immediate Local Buffer Truncation**: The client audio layer instantly zeroes the WebAudio playback buffer, silencing the speaker within 80 milliseconds.
3. **Upstream Interruption Control Frame**: The edge transmits a lightweight WebSocket interruption packet to Cloud Run. The Voice Orchestrator flushes the Gemini Live API output stream, cancels queued tool calls, and updates the conversational context window with the user's corrective clarification.

By decoupling local audio playback cancellation from backend pipeline flushing, the caller experiences natural, conversational responsiveness free of acoustic overlap.

---

## 5. Resilient Error Handling, Failure Isolation, and Emergency Human Escalation

Given the mission-critical nature of emergency healthcare routing, software timeouts or ambiguous responses must never result in an unhandled termination. The platform specifies deterministic recovery pathways across every potential systemic failure mode.

The following failure isolation matrix defines the trigger conditions, technical automated actions, and escalation criteria across system boundaries:

| Failure Mode | Trigger Condition | Automated Mitigation Action | Human Escalation Protocol |
| :--- | :--- | :--- | :--- |
| **Desk Rejection** | Hospital desk staff states no beds available or denies PM-JAY pre-auth | Exception & Ticket Agent catches denial token; updates Firestore status | Auto-routes immediately to Backup Hospital #2 without user intervention |
| **Telephony Timeout** | Hospital desk landline rings for 25 seconds without answer or returns busy signal | Terminates call; logs desk unreachable event; initiates parallel fallback | Dispatches high-priority WhatsApp/SMS alert to hospital RMO; calls Backup Hospital #2 |
| **Acoustic Edge Dropout** | Mobile WebSockets connection disconnects due to poor cellular coverage | Cloud Run persists session state in Redis with 180-second TTL | Resumes session context upon client reconnection; sends SMS confirmation if offline |
| **Package Code Ambiguity** | Vertex AI Search confidence score falls below 0.72 for PM-JAY package match | Agent halts automatic booking; restricts recommendation to general trauma | Prompts user to confirm primary symptom; routes case to District Ayushman Mitra desk |
| **Critical Clinical Emergency** | Spoken intent indicates immediate life-threatening trauma or respiratory arrest | Suspends normal triage workflow; triggers immediate geolocation lock | Initiates live SIP conference transfer to National 108 Emergency Service Dispatcher |

### 5.1 Emergency Human Escalation: National 108 Service Bridge
When the Voice Orchestrator detects explicit markers of impending clinical collapse (such as severe unconsciousness, acute trauma, or cardiopulmonary arrest), or when automated searches yield zero available critical care beds across all regional empanelled facilities within travel limits, the system enters Emergency Escalation Mode:
* The orchestrator issues an outbound SIP transfer command to bridge the user's mobile stream directly to the local **National 108 Emergency Medical Response Service**.
* In parallel, the orchestrator packages an emergency handover bundle—containing the patient's GPS coordinates, suspected clinical condition, and verified bed availability telemetry—and pushes it to the 108 Computer Aided Dispatch (CAD) console via secure webhook.
* The voice agent informs the caller: *"Aapki sthiti gambhir hai, main turant 108 emergency ambulance service ko line par jod raha hoon."* The agent remains silent on the bridge until the human emergency operator confirms voice contact.

### 5.2 Deterministic Desk Callout Failover State Machine
To guarantee that hospital desk verification does not stall emergency transit, outbound calls adhere to a strict time-bounded finite state machine:
* **Timer Initiation**: The SIP trunking client initiates outbound ringing with an absolute 25-second countdown timer.
* **Non-Response Handling**: If the call encounters a busy tone, unanswered ring timeout, or network disconnect, the state machine triggers an unreachable event.
* **Dual Execution**: The system immediately fires a secondary outbound call to the pre-calculated Backup Hospital #2 while simultaneously queuing an asynchronous pre-authorization alert to the primary hospital's Resident Medical Officer (RMO) messaging queue.

---

## 6. Telemetry, Observability, and Latency Budget Allocation

To maintain conversational coherence and trust during acute crisis situations, conversational turn-by-turn latency must remain imperceptible. AyushSync establishes an absolute system ceiling of **1.5 seconds** for round-trip voice responses.

The end-to-end processing budget is apportioned across execution stages as follows:

1. **Acoustic Edge Capture and VAD Framing (150 ms)**: Captures audio frames, executes client-side spectral filtering, validates speech boundary termination via WebAssembly VAD, and buffers packets for transport.
2. **Bidirectional Network Ingestion (100 ms)**: Transmits PCM audio payloads over secure WebSockets from the mobile client to the nearest GCP Cloud Run edge point of presence.
3. **Gemini Live Multimodal Inference and Audio Generation (700 ms)**: Performs native multimodal audio token processing, context evaluation, and initial audio token generation.
4. **Parallel Tool Calling and Grounding Retrieval (250 ms)**: Executes non-blocking asynchronous Firestore document lookups and Vertex AI Search vector similarity queries.
5. **Downstream Network Streaming and Audio Decoding (250 ms)**: Returns generated audio packets to the mobile client, where the Web Audio API jitter buffer renders playback.
6. **Total First-Byte Latency Target**: 1,450 ms (Comfortably within the 1.5-second system benchmark; actual prototype traces achieve 1.1 seconds).

### 6.1 Observability and Audit Tracing
Every interaction registers a structured trace within Google Cloud Logging. Logs capture timestamped milestones for:
* Speech onset detection timestamp (`t_vad_start`)
* Cloud Run ingestion timestamp (`t_ingest`)
* Gemini Live tool execution trigger (`t_tool_call`)
* Outbound telephony webhook handshake (`t_telephony_init`)
* User read-back confirmation timestamp (`t_confirm`)
* Pre-auth ticket generation latency (`t_ticket_complete`)

These telemetry metrics are surfaced directly on the field interface via an active Telemetry Badge, validating system responsiveness in real time.

---

## 7. Financial Unit Economics, Infrastructure Sizing, and Production Roadmap

Ensuring long-term sustainability for public health rollouts requires a low cost structure compatible with Business-to-Government (B2G) and Third-Party Administrator (TPA) procurement models.

### 7.1 Granular Cost per Resolved Voice Session
Unit economics are modeled on a standard 90-second emergency triage interaction involving code-switched voice dialogue and one autonomous outbound verification call:

| Infrastructure Component | Consumption Basis (Per 90-Sec Session) | Cost (USD) | Cost (INR Equiv. @ ₹83/$) |
| :--- | :--- | :--- | :--- |
| **Gemini Live Multimodal API** | 1.5 minutes bidirectional streaming audio I/O | \$0.028 | ₹2.32 |
| **GCP Cloud Run Microservices** | Container execution (2 vCPU, 2 GB RAM, 90s) | \$0.004 | ₹0.33 |
| **Cloud Firestore & Vertex AI Search** | 3 document reads, 1 vector similarity query | \$0.002 | ₹0.17 |
| **Outbound SIP Telephony Trunk** | 1 outbound call to hospital desk (avg 45s duration) | \$0.018 | ₹1.49 |
| **Cloud Logging & Network Egress** | Telemetry logging and WebSocket bandwidth | \$0.001 | ₹0.08 |
| **Total Unit Cost per Session** | **Fully loaded cost per verified admission** | **\$0.053** | **₹4.39 (Target: ₹4.50)** |

### 7.2 Pilot Deployment Infrastructure Sizing
For a district-level pilot supporting up to 3,000 monthly emergency interactions across 50 empanelled hospitals, baseline infrastructure costs are budgeted as follows:
* **GCP Cloud Run Compute**: Minimum 2 warm instances to prevent cold-start latency; autoscale to 10 instances during peak hours (\$65/month).
* **Cloud Firestore & Redis Memorystore**: High-availability database cluster and caching layer (\$45/month).
* **Vertex AI Search & Embeddings Index**: Managed search store for PM-JAY package guidelines (\$50/month).
* **Cloud Operations & Networking**: Regional load balancing and audit logging (\$20/month).
* **Total Base Infrastructure Cost**: **\$180/month**.

### 7.3 Economic Value Proposition
Against an operating cost of approximately ₹4.50 per session, AyushSync eliminates unnecessary ambulance transit loops. Secondary and tertiary ambulance diversions in urban and semi-urban Indian corridors incur an estimated ₹2,500 or more in wasted fuel, emergency transport surcharges, and critical clinical delay costs. By guaranteeing admission verification prior to vehicle departure, AyushSync generates a minimum return on investment exceeding 500x per avoided diversion event.

#!/usr/bin/env bash
set -euo pipefail

PROJECT_ID="${1:-${GCP_PROJECT:-ayushsync-production}}"
REGION="asia-south1"
IMAGE="asia-south1-docker.pkg.dev/${PROJECT_ID}/ayushsync/core:latest"

gcloud builds submit --tag "${IMAGE}"
gcloud run deploy ayushsync-core \
    --image "${IMAGE}" \
    --region "${REGION}" \
    --platform managed \
    --min-instances 1 \
    --max-instances 10 \
    --memory 8Gi \
    --cpu 4 \
    --session-affinity \
    --set-env-vars="GCP_PROJECT=${PROJECT_ID},GCP_REGION=${REGION},FIRESTORE_DB=(default)" \
    --set-secrets="GEMINI_API_KEY=ayushsync-gemini-key:latest,TELEPHONY_SIP_CREDENTIALS=ayushsync-telephony:latest,WHATSAPP_TOKEN=ayushsync-whatsapp:latest" \
    --allow-unauthenticated

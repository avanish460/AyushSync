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
    --timeout 3600 \
    --session-affinity \
    --set-env-vars="GCP_PROJECT=${PROJECT_ID},GCP_REGION=${REGION},FIRESTORE_DB=(default),GOOGLE_GENAI_USE_VERTEXAI=true,VERTEX_LIVE_LOCATION=us-central1,VERTEX_TEXT_LOCATION=global,GEMINI_LIVE_MODEL=gemini-live-2.5-flash-native-audio,GEMINI_TEXT_MODEL=gemini-2.5-flash,VERTEX_SEARCH_LOCATION=global" \
    --allow-unauthenticated

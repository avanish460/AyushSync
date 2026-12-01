output "cloud_run_service_url" {
  description = "Public HTTPS/WSS URL for AyushSync Core"
  value       = google_cloud_run_v2_service.ayushsync_core.uri
}

output "websocket_triage_endpoint" {
  description = "WebSocket endpoint for real-time audio edge streaming"
  value       = "${replace(google_cloud_run_v2_service.ayushsync_core.uri, "https://", "wss://")}/ws/voice-triage"
}

output "artifact_registry_image" {
  description = "Docker image URI for Cloud Build deployments"
  value       = "${var.region}-docker.pkg.dev/${var.project_id}/ayushsync/core:latest"
}

output "firestore_database" {
  description = "Firestore Native database resource name"
  value       = google_firestore_database.default.name
}

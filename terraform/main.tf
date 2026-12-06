terraform {
  required_version = ">= 1.6.0"
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 5.30"
    }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}

locals {
  services = [
    "run.googleapis.com",
    "firestore.googleapis.com",
    "secretmanager.googleapis.com",
    "artifactregistry.googleapis.com",
    "aiplatform.googleapis.com",
    "discoveryengine.googleapis.com",
    "cloudbuild.googleapis.com",
    "pubsub.googleapis.com",
    "cloudtasks.googleapis.com",
  ]
}

resource "google_project_service" "enabled_apis" {
  for_each           = toset(local.services)
  service            = each.value
  disable_on_destroy = false
}

resource "google_artifact_registry_repository" "ayushsync_repo" {
  location      = var.region
  repository_id = "ayushsync"
  description   = "Container registry for AyushSync core voice orchestrator"
  format        = "DOCKER"

  depends_on = [google_project_service.enabled_apis]
}

resource "google_firestore_database" "default" {
  name        = "(default)"
  location_id = var.region
  type        = "FIRESTORE_NATIVE"

  depends_on = [google_project_service.enabled_apis]
}

resource "google_secret_manager_secret" "gemini_api_key" {
  secret_id = "ayushsync-gemini-key"
  replication {
    user_managed {
      replicas {
        location = var.region
      }
    }
  }
  depends_on = [google_project_service.enabled_apis]
}

resource "google_secret_manager_secret" "telephony_credentials" {
  secret_id = "ayushsync-telephony"
  replication {
    user_managed {
      replicas {
        location = var.region
      }
    }
  }
  depends_on = [google_project_service.enabled_apis]
}

resource "google_secret_manager_secret" "whatsapp_token" {
  secret_id = "ayushsync-whatsapp"
  replication {
    user_managed {
      replicas {
        location = var.region
      }
    }
  }
  depends_on = [google_project_service.enabled_apis]
}

resource "google_service_account" "ayushsync_sa" {
  account_id   = "ayushsync-core-sa"
  display_name = "AyushSync Core Service Account"
}

resource "google_project_iam_member" "sa_roles" {
  for_each = toset([
    "roles/datastore.user",
    "roles/aiplatform.user",
    "roles/discoveryengine.viewer",
    "roles/secretmanager.secretAccessor",
    "roles/pubsub.publisher",
    "roles/cloudtasks.enqueuer",
  ])
  project = var.project_id
  role    = each.value
  member  = "serviceAccount:${google_service_account.ayushsync_sa.email}"
}

resource "google_cloud_run_v2_service" "ayushsync_core" {
  name     = "ayushsync-core"
  location = var.region
  ingress  = "INGRESS_TRAFFIC_ALL"

  template {
    service_account                  = google_service_account.ayushsync_sa.email
    session_affinity                 = true
    max_instance_request_concurrency = 80
    timeout                          = "3600s"

    scaling {
      min_instance_count = 1
      max_instance_count = 10
    }

    containers {
      image = "${var.region}-docker.pkg.dev/${var.project_id}/ayushsync/core:latest"

      ports {
        container_port = 8080
      }

      resources {
        limits = {
          cpu    = "4"
          memory = "8Gi"
        }
        cpu_idle = false
      }

      env {
        name  = "GCP_PROJECT"
        value = var.project_id
      }
      env {
        name  = "GCP_REGION"
        value = var.region
      }
      env {
        name  = "FIRESTORE_DB"
        value = "(default)"
      }
      env {
        name  = "GEMINI_LIVE_MODEL"
        value = var.gemini_live_model
      }
      env {
        name  = "GOOGLE_GENAI_USE_VERTEXAI"
        value = "true"
      }
      env {
        name  = "VERTEX_LIVE_LOCATION"
        value = var.vertex_live_location
      }
      env {
        name  = "VERTEX_TEXT_LOCATION"
        value = var.vertex_text_location
      }
      env {
        name  = "GEMINI_TEXT_MODEL"
        value = "gemini-2.5-flash"
      }

      env {
        name = "GEMINI_API_KEY"
        value_source {
          secret_key_ref {
            secret  = google_secret_manager_secret.gemini_api_key.secret_id
            version = "latest"
          }
        }
      }
      env {
        name = "TELEPHONY_SIP_CREDENTIALS"
        value_source {
          secret_key_ref {
            secret  = google_secret_manager_secret.telephony_credentials.secret_id
            version = "latest"
          }
        }
      }
      env {
        name = "WHATSAPP_TOKEN"
        value_source {
          secret_key_ref {
            secret  = google_secret_manager_secret.whatsapp_token.secret_id
            version = "latest"
          }
        }
      }

      startup_probe {
        http_get {
          path = "/health"
        }
      }
    }
  }

  depends_on = [
    google_project_service.enabled_apis,
    google_firestore_database.default,
    google_artifact_registry_repository.ayushsync_repo,
  ]
}

resource "google_cloud_run_v2_service_iam_member" "public_invoker" {
  location = google_cloud_run_v2_service.ayushsync_core.location
  name     = google_cloud_run_v2_service.ayushsync_core.name
  role     = "roles/run.invoker"
  member   = "allUsers"
}

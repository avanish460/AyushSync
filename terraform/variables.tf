variable "project_id" {
  description = "GCP Project ID for AyushSync deployment"
  type        = string
  default     = "ayushsync-production"
}

variable "region" {
  description = "GCP region enforcing Indian healthcare data locality"
  type        = string
  default     = "asia-south1"
}

variable "gemini_live_model" {
  description = "Vertex AI Gemini Live Multimodal API model identifier"
  type        = string
  default     = "gemini-live-2.5-flash-native-audio"
}

variable "vertex_live_location" {
  description = "Supported Vertex AI region for Gemini Live API"
  type        = string
  default     = "us-central1"
}

variable "vertex_text_location" {
  description = "Vertex AI location for Gemini text reasoning"
  type        = string
  default     = "global"
}

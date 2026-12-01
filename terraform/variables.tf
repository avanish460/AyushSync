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
  description = "Gemini Live Multimodal API model identifier"
  type        = string
  default     = "gemini-2.0-flash-exp"
}

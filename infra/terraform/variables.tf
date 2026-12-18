variable "project_id" {
  description = "Google Cloud project ID where the agent resources will be deployed."
  type        = string
}

variable "region" {
  description = "Google Cloud region for Cloud Run, Artifact Registry, and Cloud SQL."
  type        = string
  default     = "us-central1"
}

variable "service_name" {
  description = "Base name for the Cloud Run service and related resources."
  type        = string
  default     = "whitman-birthday-card-agent"
}

variable "container_image" {
  description = "Full container image URI in Artifact Registry (e.g., us-central1-docker.pkg.dev/PROJECT/REPO/agent:latest)."
  type        = string
}

variable "model_lite" {
  description = "Gemini model ID for lightweight tasks (parsing, zodiac, compaction)."
  type        = string
  default     = "gemini-3.5-flash-lite"
}

variable "model_fast" {
  description = "Gemini model ID for coordination, research, review, and delivery."
  type        = string
  default     = "gemini-3.5-flash"
}

variable "model_reasoning" {
  description = "Gemini model ID for creative Walt Whitman poem composition."
  type        = string
  default     = "gemini-4-neon"
}

variable "db_tier" {
  description = "Cloud SQL machine tier for persistent ADK session storage."
  type        = string
  default     = "db-f1-micro"
}

variable "db_deletion_protection" {
  description = "Enable deletion protection on the Cloud SQL instance (set true in production)."
  type        = bool
  default     = false
}

variable "enable_cloud_dlp" {
  description = "Enable Google Cloud Sensitive Data Protection (DLP) for memory PII redaction."
  type        = bool
  default     = true
}

variable "allow_unauthenticated" {
  description = "Whether to allow public unauthenticated access to Cloud Run (false by default)."
  type        = bool
  default     = false
}

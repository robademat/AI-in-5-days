output "cloud_run_url" {
  description = "URL of the deployed Cloud Run agent service."
  value       = google_cloud_run_v2_service.agent.uri
}

output "runtime_service_account_email" {
  description = "Service account email used by the agent runtime."
  value       = google_service_account.agent_runtime.email
}

output "artifact_registry_repository" {
  description = "Artifact Registry repository path for pushing container images."
  value       = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.agent_repo.repository_id}"
}

output "artifacts_bucket_name" {
  description = "GCS bucket for staging and published card artifacts."
  value       = google_storage_bucket.agent_artifacts.name
}

output "cloud_sql_connection_name" {
  description = "Cloud SQL instance connection name for persistent ADK sessions."
  value       = google_sql_database_instance.sessions.connection_name
}

output "database_url_secret_id" {
  description = "Secret Manager secret ID storing SESSION_DATABASE_URL."
  value       = google_secret_manager_secret.database_url.secret_id
}

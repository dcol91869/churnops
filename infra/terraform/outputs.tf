output "service_url" {
  value = google_cloud_run_v2_service.scoring.uri
}

output "image_repository" {
  value = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.images.repository_id}"
}

output "registry_bucket" {
  value = google_storage_bucket.registry.name
}

output "workload_identity_provider" {
  description = "Set as GitHub variable GCP_WIF_PROVIDER"
  value       = google_iam_workload_identity_pool_provider.github.name
}

output "deployer_service_account" {
  description = "Set as GitHub variable GCP_DEPLOYER_SA"
  value       = google_service_account.deployer.email
}

output "runtime_service_account" {
  value = google_service_account.runtime.email
}

output "monitor_service_account" {
  value = google_service_account.monitor.email
}

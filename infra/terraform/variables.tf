variable "project_id" {
  description = "GCP project ID"
  type        = string
}

variable "region" {
  description = "Region for Cloud Run, Artifact Registry and buckets"
  type        = string
  default     = "australia-southeast1"
}

variable "github_repository" {
  description = "owner/repo allowed to deploy through Workload Identity Federation"
  type        = string
  default     = "dcol91869/churnops"
}

variable "service_name" {
  type    = string
  default = "churn-scoring"
}

variable "image" {
  description = "Initial container image. CI deploys new revisions afterwards; Terraform ignores image changes."
  type        = string
  default     = "us-docker.pkg.dev/cloudrun/container/hello"
}

variable "allow_unauthenticated" {
  description = "Expose the scoring API publicly. Keep false for real customer data."
  type        = bool
  default     = false
}

variable "min_instances" {
  description = "0 = scale to zero (near-zero idle cost, cold starts). 1 = no cold starts."
  type        = number
  default     = 0
}

variable "max_instances" {
  description = "Hard cap on instances, which also caps spend"
  type        = number
  default     = 3
}

variable "alert_email" {
  description = "Email for drift and error alerts (empty = no notification channel)"
  type        = string
  default     = ""
}

variable "monitor_schedule" {
  description = "Cron schedule (Australia/Sydney) for the drift-monitoring job"
  type        = string
  default     = "0 6 * * *"
}

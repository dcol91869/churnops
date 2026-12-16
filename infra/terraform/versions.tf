terraform {
  required_version = ">= 1.6"
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 6.0"
    }
  }
  # Configure a remote backend before using this for real, e.g.:
  # backend "gcs" { bucket = "my-tf-state"; prefix = "churnops" }
}

provider "google" {
  project = var.project_id
  region  = var.region
}

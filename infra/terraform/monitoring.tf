# ---------------------------------------------------------------- prediction logs → BigQuery
resource "google_bigquery_dataset" "monitoring" {
  dataset_id                  = "churn_monitoring"
  location                    = var.region
  default_table_expiration_ms = 1000 * 60 * 60 * 24 * 400 # ~13 months: covers the 90-day label delay with room to spare
  depends_on                  = [google_project_service.apis]
}

resource "google_logging_project_sink" "predictions" {
  name                   = "churn-predictions-to-bq"
  destination            = "bigquery.googleapis.com/projects/${var.project_id}/datasets/${google_bigquery_dataset.monitoring.dataset_id}"
  filter                 = "resource.type=\"cloud_run_revision\" AND resource.labels.service_name=\"${var.service_name}\" AND jsonPayload.event=\"prediction\""
  unique_writer_identity = true

  bigquery_options {
    use_partitioned_tables = true
  }
}

resource "google_bigquery_dataset_iam_member" "sink_writer" {
  dataset_id = google_bigquery_dataset.monitoring.dataset_id
  role       = "roles/bigquery.dataEditor"
  member     = google_logging_project_sink.predictions.writer_identity
}

# ---------------------------------------------------------------- daily drift job
resource "google_cloud_run_v2_job" "drift_monitor" {
  name                = "churn-drift-monitor"
  location            = var.region
  deletion_protection = false

  template {
    template {
      service_account = google_service_account.monitor.email
      max_retries     = 1
      timeout         = "900s"
      containers {
        image   = var.image
        command = ["python", "-m", "churnops.monitoring.job"]
        env {
          name  = "GCP_PROJECT"
          value = var.project_id
        }
        env {
          name  = "BQ_DATASET"
          value = google_bigquery_dataset.monitoring.dataset_id
        }
        env {
          name  = "REPORT_BUCKET"
          value = google_storage_bucket.registry.name
        }
        env {
          name  = "LOOKBACK_HOURS"
          value = "24"
        }
        resources {
          limits = {
            cpu    = "1"
            memory = "1Gi"
          }
        }
      }
    }
  }

  lifecycle {
    ignore_changes = [template[0].template[0].containers[0].image, client, client_version]
  }
  depends_on = [google_project_service.apis]
}

resource "google_cloud_run_v2_job_iam_member" "scheduler_invoke" {
  name     = google_cloud_run_v2_job.drift_monitor.name
  location = var.region
  role     = "roles/run.invoker"
  member   = "serviceAccount:${google_service_account.scheduler.email}"
}

resource "google_cloud_scheduler_job" "drift_daily" {
  name      = "churn-drift-daily"
  region    = var.region
  schedule  = var.monitor_schedule
  time_zone = "Australia/Sydney"

  http_target {
    http_method = "POST"
    uri         = "https://run.googleapis.com/v2/projects/${var.project_id}/locations/${var.region}/jobs/${google_cloud_run_v2_job.drift_monitor.name}:run"
    oauth_token {
      service_account_email = google_service_account.scheduler.email
    }
  }
  depends_on = [google_project_service.apis]
}

# ---------------------------------------------------------------- alerting
resource "google_monitoring_notification_channel" "email" {
  count        = var.alert_email == "" ? 0 : 1
  display_name = "churnops alerts"
  type         = "email"
  labels = {
    email_address = var.alert_email
  }
}

resource "google_monitoring_alert_policy" "drift" {
  display_name = "churnops: data drift alert"
  combiner     = "OR"

  conditions {
    display_name = "drift_report with status=alert"
    condition_matched_log {
      filter = "resource.type=\"cloud_run_job\" AND resource.labels.job_name=\"${google_cloud_run_v2_job.drift_monitor.name}\" AND jsonPayload.event=\"drift_report\" AND jsonPayload.status=\"alert\""
    }
  }

  alert_strategy {
    notification_rate_limit {
      period = "3600s"
    }
    auto_close = "86400s"
  }

  notification_channels = google_monitoring_notification_channel.email[*].id
  documentation {
    content   = "Input or prediction drift exceeded the PSI alert threshold. See docs/RUNBOOK.md#drift-alert."
    mime_type = "text/markdown"
  }
}

resource "google_monitoring_alert_policy" "errors" {
  display_name = "churnops: scoring 5xx rate"
  combiner     = "OR"

  conditions {
    display_name = "5xx responses > 0.5 req/s for 5 min"
    condition_threshold {
      filter          = "resource.type=\"cloud_run_revision\" AND resource.labels.service_name=\"${var.service_name}\" AND metric.type=\"run.googleapis.com/request_count\" AND metric.labels.response_code_class=\"5xx\""
      comparison      = "COMPARISON_GT"
      threshold_value = 0.5
      duration        = "300s"
      aggregations {
        alignment_period   = "60s"
        per_series_aligner = "ALIGN_RATE"
      }
    }
  }

  notification_channels = google_monitoring_notification_channel.email[*].id
  documentation {
    content   = "Scoring service is returning server errors. See docs/RUNBOOK.md#rollback."
    mime_type = "text/markdown"
  }
}

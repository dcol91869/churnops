"""Scheduled drift-monitoring job (Cloud Run Job, triggered daily by Cloud Scheduler).

1. Pull the last LOOKBACK_HOURS of prediction log rows that the logging sink streamed to BigQuery.
2. Compare their feature distributions and scores with the reference profile baked into the image.
3. Write the report to GCS and emit it as a structured log line. A log-based alert policy
   (infra/terraform/monitoring.tf) pages when status == "alert", and the retrain workflow can be
   triggered from that alert.

Environment:
  GCP_PROJECT, BQ_DATASET, BQ_TABLE (default run_googleapis_com_stdout), REPORT_BUCKET,
  LOOKBACK_HOURS (default 24), MODEL_DIR (default /app/model), MIN_ROWS (default 500)
"""

from __future__ import annotations

import json
import os
import sys
from datetime import UTC, datetime

import pandas as pd

from ..model import load_bundle
from ..schema import FEATURES, validate_frame
from .drift import detect


def fetch_predictions(project: str, dataset: str, table: str, hours: int) -> pd.DataFrame:
    from google.cloud import bigquery  # optional dependency: churnops[gcp]

    client = bigquery.Client(project=project)
    # Log sink tables are partitioned by timestamp; the filter prunes partitions.
    sql = f"""
        SELECT jsonPayload.features AS features
        FROM `{project}.{dataset}.{table}`
        WHERE timestamp >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL @hours HOUR)
          AND jsonPayload.event = 'prediction'
    """
    job = client.query(
        sql,
        job_config=bigquery.QueryJobConfig(query_parameters=[bigquery.ScalarQueryParameter("hours", "INT64", hours)]),
    )
    rows = [dict(r["features"]) for r in job.result()]
    return pd.DataFrame(rows, columns=FEATURES)


def main() -> int:
    project = os.environ["GCP_PROJECT"]
    model, meta, profile = load_bundle(os.environ.get("MODEL_DIR", "/app/model"))
    df = fetch_predictions(
        project,
        os.environ.get("BQ_DATASET", "churn_monitoring"),
        os.environ.get("BQ_TABLE", "run_googleapis_com_stdout"),
        int(os.environ.get("LOOKBACK_HOURS", "24")),
    )
    if len(df):
        df = validate_frame(df, require_target=False)
    report = detect(
        profile, df, model.predict_proba(df) if len(df) else None, min_rows=int(os.environ.get("MIN_ROWS", "500"))
    )
    report.update(
        event="drift_report", model_version=meta.version, generated_at=datetime.now(UTC).isoformat(timespec="seconds")
    )

    bucket = os.environ.get("REPORT_BUCKET")
    if bucket:
        from google.cloud import storage

        name = f"drift-reports/{report['generated_at'][:10]}/{meta.version}.json"
        storage.Client(project=project).bucket(bucket).blob(name).upload_from_string(
            json.dumps(report, default=float), content_type="application/json"
        )
        report["report_uri"] = f"gs://{bucket}/{name}"

    severity = {"alert": "ERROR", "warn": "WARNING"}.get(report["status"], "INFO")
    print(json.dumps({**report, "severity": severity}, default=float), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

# Architecture and design decisions

## Components

| Component | GCP service | Identity | Notes |
|---|---|---|---|
| Scoring API | Cloud Run service `churn-scoring` | `churn-scoring-runtime` (no project roles) | Private by default; scale 0–3 |
| Drift monitor | Cloud Run Job `churn-drift-monitor` | `churn-drift-monitor` (BigQuery read, bucket write) | Same image as the API, different command |
| Scheduler | Cloud Scheduler `churn-drift-daily` | `churn-scheduler` (run.invoker on the job only) | 06:00 Sydney |
| Model registry | GCS bucket `<project>-churnops-registry` | deployer: objectAdmin | Object versioning on |
| Images | Artifact Registry `churnops` | deployer: writer | Keeps the 20 most recent |
| Prediction store | BigQuery `churn_monitoring` via a log sink | sink writer identity | Partitioned; ~13-month expiry |
| CI/CD | GitHub Actions | `churnops-github-deployer` via WIF | Only `dcol91869/churnops` can authenticate |
| Experiment tracking | MLflow (SQLite locally; CI uploads `mlflow.db` as an artefact) | – | Swap `MLFLOW_TRACKING_URI` for a hosted server |

## Key decisions

### 1. Bake the model into the image
Each Cloud Run revision contains exactly one model version. **Rollback = shift traffic to the previous
revision**, which takes seconds and needs no registry access. The trade-off is a rebuild per model,
about 2 minutes in CI, which is acceptable at weekly cadence.

*Alternative:* load from GCS at startup. Faster model swaps, but the running artefact is no longer
pinned to the revision, and cold starts depend on a network fetch.

### 2. A file-based registry next to MLflow
MLflow answers "what did we try?". The registry answers "what is allowed to run?". Keeping the
deployable registry as plain versioned files in GCS means:
- serving never depends on an MLflow server being up
- promotion is an atomic rewrite of `aliases.json`, with bucket versioning as a second safety net
- `history.jsonl` is an audit log a regulator or client can read

### 3. Gate on the newest labelled data, for both models
The champion and the challenger are scored on the same most recent holdout. Comparing a challenger's
test score with the champion's months-old training-time score would reward whichever model saw the
easier period.

### 4. Calibrated probabilities and an economic threshold
Retention budgets are set in dollars. Isotonic calibration makes "0.3" mean a 30% chance, and the
threshold maximises `TP × (value × save_rate − cost) − FP × cost`. Changing the offer cost changes the
threshold, not the model.

### 5. PSI for alerting, p-values for context
With thousands of rows, KS/χ² p-values flag trivial shifts as "significant" (see `nps_score` in the
README drift table: p = 3.5e-09, PSI 0.065). PSI measures the size of the shift, so alerts fire on
shifts big enough to matter.

### 6. Monitor calibration, not just ranking
Concept drift in the test scenario left ROC-AUC unchanged but tripled calibration error. If the model's
probabilities are wrong, retention spend is wrong even when the ranking is right.

### 7. Keyless CI auth
Workload Identity Federation exchanges GitHub's OIDC token for short-lived GCP credentials. The
provider's `attribute_condition` limits it to this repository, and the deployer can only `actAs` the
two runtime service accounts.

## Data flow for one prediction

```
client ──POST /v1/predict──▶ Cloud Run (pydantic validation → bundle.predict_proba → threshold)
                                 │
                                 ├─▶ response {probability, flag, model_version, request_id}
                                 └─▶ stdout JSON {"event":"prediction", features, score, model_version}
                                          │ Cloud Logging
                                          ▼ log sink (filter: jsonPayload.event="prediction")
                                     BigQuery churn_monitoring.run_googleapis_com_stdout
                                          │ daily
                                          ▼
                                     drift job → report (GCS) + structured log → alert policy
```

## Scaling and cost

- `cpu_idle = true` with `min_instances = 0`: billed only while handling requests.
- `max_instances = 3` with concurrency 40 is about 120 concurrent requests, and doubles as a spend cap.
- Batch endpoint (up to 1,000 rows) for nightly CRM scoring; for millions of rows, use a Cloud Run Job
  or BigQuery ML batch prediction with the same bundle.

## Production hardening not done here

- Remote Terraform state (GCS backend) and a separate staging project
- Hosted MLflow (Cloud Run + Cloud SQL + GCS artefacts)
- Shadow deployment (score with both models, serve the champion) before canary
- A feature store if online features are added (currently all features arrive in the request)
- Fairness review if protected attributes, or close proxies for them, are ever added (`region` is the
  closest today)

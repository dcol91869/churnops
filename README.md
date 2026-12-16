# churnops

![churnops: production MLOps on Google Cloud](docs/assets/churnops-banner.png)

**A production-style MLOps pipeline on Google Cloud, end to end:** train → tune → track → gate →
ship → monitor → retrain → roll back.

The model is a customer-churn classifier, but the point of the repo is everything *around* the model:
the controls that let a team put a model into production, know when it's going wrong, and recover
quickly when it does.

[![CI](https://github.com/dcol91869/churnops/actions/workflows/ci.yml/badge.svg)](https://github.com/dcol91869/churnops/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11%2B-blue)
![GCP](https://img.shields.io/badge/GCP-Cloud%20Run%20%7C%20BigQuery%20%7C%20GCS-4285F4)
![licence](https://img.shields.io/badge/licence-Apache--2.0-green)

```mermaid
flowchart LR
    subgraph CI["GitHub Actions"]
        D[(training data<br/>BigQuery / synthetic)] --> T[train<br/>Optuna + LightGBM]
        T --> C[calibrate + pick<br/>value-maximising threshold]
        C --> G{champion /<br/>challenger gate}
        G -- pass --> R[(model registry<br/>GCS, versioned)]
        G -- fail --> X[keep champion]
        T -. params, metrics, plots .-> M[(MLflow)]
    end
    R --> B[build image<br/>model baked in] --> AR[(Artifact Registry)]
    AR --> CR[Cloud Run<br/>candidate → canary → 100%]
    CR -- prediction logs --> L[Cloud Logging] -- sink --> BQ[(BigQuery)]
    BQ --> J[drift job<br/>Cloud Run Job, daily] -- alert --> A[Cloud Monitoring<br/>email / page]
    A -. drift-alert dispatch .-> T
```

## Results (synthetic data, out-of-time test set)

| Metric | LightGBM (tuned, calibrated) | Logistic-regression baseline |
|---|---:|---:|
| ROC-AUC | **0.825** | 0.808 |
| PR-AUC | **0.480** | 0.455 |
| Expected calibration error | 0.015 | – |
| Lift in top 10% | 4.3× | – |
| Precision / recall at chosen threshold | 0.50 / 0.51 | – |
| Net retention value per 1,000 customers | **$5,350** | – |

The threshold (0.31) isn't 0.5 or a guess: it maximises expected value under explicit retention
economics (customer value × save rate − offer cost) set in `metrics.RetentionEconomics`.

<p>
<img src="docs/img/calibration.png" width="32%" alt="calibration curve">
<img src="docs/img/precision_recall.png" width="32%" alt="precision-recall curve">
<img src="docs/img/feature_importance.png" width="34%" alt="feature importance">
</p>

### Drift detection, verified

| Scenario | What changed | Detector result |
|---|---|---|
| Fresh sample, same distribution | nothing | ✅ OK: all PSI < 0.1; prediction PSI 0.001 |
| Price rise, more support tickets, region mix shift, higher churn for monthly contracts | covariate + concept drift | 🚨 ALERT: tickets PSI 0.42, region 0.22, charges 0.22; prediction PSI 0.13 |

Note on concept drift: when labels arrived, the model still *ranked* customers well (ROC-AUC 0.83), but
its probabilities were badly off (ECE 0.10; predicting 19% churn when 29% actually churned). Monitoring
therefore checks **calibration as well as AUC**. A ranking-only check would have missed this.

## What's in the box

| Stage | Implementation | Why it matters |
|---|---|---|
| **Data contract** | `schema.py`: one feature list and pydantic request model shared by training, serving and monitoring | Stops training/serving skew, the most common silent ML failure |
| **Splitting** | Out-of-time: train on older months, calibrate on the next, test on the most recent | Random splits overstate accuracy for anything time-dependent |
| **Tuning** | Optuna TPE over LightGBM (leaves, depth controls, regularisation, class weight), early stopping, PR-AUC objective | PR-AUC is the honest metric at a ~13% positive rate |
| **Baseline** | Regularised logistic regression on every run | The complex model must earn its complexity; the gate enforces it |
| **Calibration** | Isotonic regression on the validation window | Retention teams act on probabilities, not ranks |
| **Decision threshold** | Maximises expected net value under stated economics | Ties the model to money, not to an arbitrary 0.5 |
| **Tracking** | MLflow: params, metrics, plots, slice metrics, git SHA, data fingerprint | Any production model can be traced to its code and data |
| **Quality gate** | AUC floor, ECE ceiling, beats baseline, no regression vs champion on the *same* recent holdout (PR-AUC, ROC-AUC, net value), no segment worse by > 0.03 AUC | Stops a model that looks good on average but hurts one customer segment |
| **Registry** | Versioned bundles + `champion` / `previous_champion` aliases + append-only history, mirrored to a versioned GCS bucket | One-command rollback, full audit trail |
| **Serving** | FastAPI on Cloud Run; model baked into the image; input validation; batch scoring; Prometheus metrics; structured prediction logs | Each revision is immutable; bad input rejected at the edge |
| **Delivery** | GitHub Actions → Artifact Registry → Cloud Run tagged candidate → smoke test → 10% canary → 100% | No big-bang releases |
| **Auth** | Workload Identity Federation (no service-account keys), restricted to this repo; least-privilege service accounts | Nothing long-lived to leak |
| **Monitoring** | Prediction logs → BigQuery via log sink; daily Cloud Run Job computes PSI/KS/χ² + missing-rate + prediction drift; log-based alert policy; 5xx alert | Problems surface before the quarterly business review |
| **Retraining** | Weekly, manual, or triggered by a drift alert (`repository_dispatch`) → gate → auto-deploy only if it passes | Retraining is routine, not a fire drill |
| **Infrastructure** | Terraform: APIs, Artifact Registry, GCS, service accounts, WIF, Cloud Run service + job, Scheduler, BigQuery, log sink, alert policies | Reproducible environments |
| **Cost control** | Scale to zero, `max_instances` cap, image and bucket-version lifecycle rules | A demo project shouldn't run up a bill |

## Quick start (local, no cloud needed)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

make data      # synthetic training data
make train     # Optuna + MLflow, registers v0001
make gate      # quality gate, promotes to champion
make serve     # http://127.0.0.1:8080/docs
make drift     # stable traffic → OK; drifted traffic → ALERT (exit 2)
mlflow ui --backend-store-uri sqlite:///mlflow.db   # browse experiments
```

Score a customer:

```bash
curl -s -X POST localhost:8080/v1/predict -H 'Content-Type: application/json' -d @examples/request.json
```
```json
{"model_version":"v0001","threshold":0.30968,"predictions":[
  {"customer_id":"C-1001","churn_probability":0.999,"flag_for_retention":true},
  {"customer_id":"C-1002","churn_probability":0.01384,"flag_for_retention":false}]}
```

C-1001 is a two-month-old basic customer on a monthly invoice plan with four support tickets, two late
payments and almost no logins: about as risky as a profile gets. C-1002 is a four-year enterprise
customer on an annual contract.

## Deploying to Google Cloud

1. `cd infra/terraform && cp terraform.tfvars.example terraform.tfvars` and set `project_id` (and `alert_email`).
2. `terraform init && terraform apply`
3. In GitHub → Settings → Secrets and variables → **Variables**, add values from `terraform output`:
   `GCP_PROJECT_ID`, `GCP_REGION`, `GCP_WIF_PROVIDER`, `GCP_DEPLOYER_SA`, `GCP_REGISTRY_BUCKET`
   (optional: `TRAINING_QUERY` to train on BigQuery data instead of synthetic).
4. Run **Retrain** (Actions tab). It trains, gates, pushes the registry to GCS and, if the gate
   passes, calls **Deploy**.

With `min_instances = 0` the service scales to zero, so idle cost is close to nothing. The deploy and
retrain workflows skip themselves until `GCP_PROJECT_ID` is set, so CI stays green on forks.

## Repository layout

```
src/churnops/
  schema.py            feature contract shared by every stage
  data.py              synthetic generator (with drift knobs) + out-of-time split
  train.py             tuning, refit, calibration, threshold, baseline, slices, MLflow
  metrics.py           AUC/PR-AUC/ECE/lift + retention economics
  gate.py              champion/challenger policy
  registry.py          versioned bundles, aliases, rollback, audit log
  model.py             deployable bundle
  serving/app.py       FastAPI scoring API
  monitoring/drift.py  PSI / KS / χ² / missing-rate / prediction drift
  monitoring/job.py    Cloud Run Job: BigQuery → drift report → GCS + alert log
  cli.py               generate | train | gate | promote | rollback | export | serve | monitor
infra/terraform/       all GCP resources
.github/workflows/     ci.yml, deploy.yml, retrain.yml
docs/                  ARCHITECTURE.md, RUNBOOK.md, MODEL_CARD.md
tests/                 25 tests: schema, leakage, metrics, drift, gate, registry, API, CLI
```

## Docs

- [Architecture and design decisions](docs/ARCHITECTURE.md)
- [Runbook: deploy, rollback, drift alert, incident](docs/RUNBOOK.md)
- [Model card](docs/MODEL_CARD.md)

## About the data

The dataset is synthetic, generated by `data.py` with a documented process that includes realistic
non-linearities (an onboarding-churn cliff, a support-ticket escalation threshold, low usage combined
with no lock-in, price sensitivity on the basic plan). That keeps the repo free of licensing questions
and lets the drift tests inject *known* shifts. To use real data, point `TRAINING_QUERY` at a BigQuery
table with the columns in `schema.py`; nothing else changes.

## Licence

Apache-2.0

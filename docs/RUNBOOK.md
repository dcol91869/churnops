# Runbook

Variables used below: `REGION=australia-southeast1`, `SERVICE=churn-scoring`, `BUCKET=<project>-churnops-registry`.

## Deploy a model

Normal path: **Actions → Retrain → Run workflow.** It trains, gates, and calls Deploy only if the gate passes.

Deploy a specific registered version (for example after a manual review):

```bash
gh workflow run deploy.yml -f model_ref=v0007 -f canary_percent=10
```

Deploy flow: build → push → new revision with **0% traffic**, tagged `candidate` → smoke test on the
candidate URL → canary % for 5 minutes → 100%.

## Rollback

**Fastest (seconds): route traffic back to the previous Cloud Run revision.**

```bash
gcloud run revisions list --service $SERVICE --region $REGION --limit 5
gcloud run services update-traffic $SERVICE --region $REGION --to-revisions <previous-revision>=100
```

**Then make the registry agree**, so the next retrain compares against the right champion:

```bash
gcloud storage rsync -r gs://$BUCKET/registry registry
churnops rollback --registry registry --reason "INC-123: calibration regression"
gcloud storage rsync -r registry gs://$BUCKET/registry
```

If `aliases.json` itself was corrupted, restore an earlier generation (bucket versioning is on):

```bash
gcloud storage ls -a gs://$BUCKET/registry/aliases.json
gcloud storage cp gs://$BUCKET/registry/aliases.json#<generation> gs://$BUCKET/registry/aliases.json
```

### When to roll back immediately
- 5xx alert firing on a revision deployed in the last 24 hours
- `/v1/predict` latency p95 > 1 s after a deploy
- Flag rate (`churn_predictions_total{decision="flag"}` share) moves by more than ±50% right after a deploy
  without a matching change in drift

## Drift alert

1. **Open the report:** `gs://$BUCKET/drift-reports/<date>/<version>.json`, or the alert's log entry.
2. **Is it real?**
   - Only one feature, moving sharply, with a missing-rate jump → usually an **upstream data bug**
     (renamed field, unit change, broken join). Fix the source and do **not** retrain on broken data.
   - Several related features moving gradually (prices, tickets, region mix) → genuine **population change**.
3. **Is the model still right?** If labels for the period exist:
   ```bash
   churnops monitor --data labelled_recent.parquet   # adds ROC-AUC and ECE vs reference
   ```
   - AUC fine, ECE above 0.05 → probabilities are off; retraining usually fixes it (recalibration).
   - AUC down by more than 0.05 → retrain; check whether new features are needed.
4. **Retrain:** `gh workflow run retrain.yml` (or let the drift alert dispatch it). The gate still
   applies: if the new model is not better on recent data, it won't ship.
5. **Tell the business** if flag rates will change materially: retention budgets are sized off them.

## Scoring incident checklist

| Symptom | Check | Likely fix |
|---|---|---|
| 422s spike | Client payload: new category or field rename | Coordinate with the client; extend `schema.CATEGORIES` and retrain if the category is real |
| 5xx | `gcloud run services logs read $SERVICE` | Roll back the revision |
| Cold-start latency | Revision min instances | `min_instances = 1` in Terraform (costs ~1 vCPU-hour per hour) |
| All scores ~equal | Bundle/feature mismatch | Roll back; check `/v1/model` features against `schema.FEATURES` |

## Routine

| Cadence | Task |
|---|---|
| Daily (automatic) | Drift job |
| Weekly (automatic) | Retrain + gate |
| Monthly | Review gate history (`history.jsonl`), slice metrics, flag rate vs retention-team capacity |
| Quarterly | Revisit `RetentionEconomics` with the business; the threshold depends on it |

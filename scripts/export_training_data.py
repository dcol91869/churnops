"""Export a labelled training snapshot from BigQuery to Parquet.

The query must return the columns in churnops.schema (FEATURES + snapshot_month + churned_90d).
Example (TRAINING_QUERY repo variable):

    SELECT * FROM `my-project.analytics.churn_training_snapshots`
    WHERE snapshot_month >= FORMAT_DATE('%Y-%m', DATE_SUB(CURRENT_DATE(), INTERVAL 15 MONTH))
"""

from __future__ import annotations

import argparse
from pathlib import Path

from churnops.schema import validate_frame


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--query", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from google.cloud import bigquery

    rows = [dict(r) for r in bigquery.Client(project=a.project).query(a.query).result()]
    import pandas as pd

    df = validate_frame(pd.DataFrame(rows))  # fail fast on schema problems before spending compute
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)
    print(f"exported {len(df):,} rows")


if __name__ == "__main__":
    main()

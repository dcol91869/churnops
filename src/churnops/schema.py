"""Single source of truth for the feature contract.

Training, serving and monitoring all import from here, so a feature can't be added in one place
and silently missed in another (the most common cause of training/serving skew).
"""

from __future__ import annotations

from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field

TARGET = "churned_90d"
TIME_COL = "snapshot_month"
ID_COL = "customer_id"

NUMERIC = [
    "tenure_months",
    "monthly_charges",
    "num_seats",
    "support_tickets_90d",
    "avg_session_minutes",
    "logins_30d",
    "late_payments_12m",
    "discount_pct",
    "nps_score",
]
CATEGORICAL = ["plan", "contract", "payment_method", "region"]
FEATURES = NUMERIC + CATEGORICAL

CATEGORIES: dict[str, list[str]] = {
    "plan": ["basic", "pro", "enterprise"],
    "contract": ["monthly", "annual"],
    "payment_method": ["card", "invoice", "direct_debit"],
    "region": ["NSW", "VIC", "QLD", "WA", "SA", "other"],
}


class CustomerFeatures(BaseModel):
    """Request schema for one scoring request. Bounds reject obviously corrupt inputs at the edge."""

    tenure_months: int = Field(ge=0, le=600)
    monthly_charges: float = Field(ge=0, le=100_000)
    num_seats: int = Field(ge=1, le=100_000)
    support_tickets_90d: int = Field(ge=0, le=10_000)
    avg_session_minutes: float = Field(ge=0, le=1_440)
    logins_30d: int = Field(ge=0, le=10_000)
    late_payments_12m: int = Field(ge=0, le=12)
    discount_pct: float = Field(ge=0, le=100)
    nps_score: int | None = Field(default=None, ge=0, le=10)
    plan: Literal["basic", "pro", "enterprise"]
    contract: Literal["monthly", "annual"]
    payment_method: Literal["card", "invoice", "direct_debit"]
    region: Literal["NSW", "VIC", "QLD", "WA", "SA", "other"]


class SchemaError(ValueError):
    pass


def validate_frame(df: pd.DataFrame, require_target: bool = True) -> pd.DataFrame:
    """Validate a training / batch-scoring frame. Returns a typed copy or raises SchemaError."""
    needed = FEATURES + ([TARGET] if require_target else [])
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise SchemaError(f"missing columns: {missing}")
    out = df.copy()
    for c in NUMERIC:
        out[c] = pd.to_numeric(out[c], errors="coerce")
        if c != "nps_score" and out[c].isna().any():
            raise SchemaError(f"non-numeric or null values in {c}")
        if (out[c].dropna() < 0).any():
            raise SchemaError(f"negative values in {c}")
    for c in CATEGORICAL:
        bad = set(out[c].dropna().unique()) - set(CATEGORIES[c])
        if bad:
            raise SchemaError(f"unknown categories in {c}: {sorted(bad)}")
        out[c] = pd.Categorical(out[c], categories=CATEGORIES[c])
    if require_target:
        if not set(out[TARGET].unique()) <= {0, 1}:
            raise SchemaError(f"{TARGET} must be 0/1")
        out[TARGET] = out[TARGET].astype(int)
    return out

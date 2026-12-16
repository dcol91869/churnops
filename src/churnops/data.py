"""Synthetic churn data with a documented generative process, plus time-based splitting.

Why synthetic: it lets the repo run end to end with no data-licensing questions, and lets us inject
*known* covariate and concept drift to prove the monitoring works. Swap `load()` for a BigQuery
query (see docs/ARCHITECTURE.md) to use real data; nothing downstream changes.

Generative story (per customer snapshot):
  - plan, contract, payment method, region drawn from fixed mixes
  - usage (logins, session length) depends on plan; tickets depend on usage and plan
  - churn log-odds combine linear effects with realistic non-linearities: an onboarding cliff in
    the first months, a support-ticket escalation threshold, saturating late-payment effects,
    low-usage x monthly-contract and price x plan interactions, a regional competitor effect and
    a detractor-only NPS effect, plus noise
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .schema import CATEGORIES, ID_COL, TARGET, TIME_COL, validate_frame


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def generate(
    n: int = 20_000,
    months: int = 12,
    seed: int = 42,
    start: str = "2025-01",
    price_shift: float = 0.0,
    ticket_shift: float = 0.0,
    region_mix: dict[str, float] | None = None,
    concept_shift: float = 0.0,
) -> pd.DataFrame:
    """Generate `n` customer snapshots spread across `months` monthly cohorts.

    Drift knobs (all 0 = reference distribution):
      price_shift    fractional price increase, e.g. 0.15 = +15% charges (covariate drift)
      ticket_shift   additive Poisson rate on support tickets (covariate drift)
      region_mix     override region probabilities (covariate drift on a categorical)
      concept_shift  extra churn log-odds for monthly contracts (concept drift: P(y|x) changes)
    """
    rng = np.random.default_rng(seed)
    plan = rng.choice(CATEGORIES["plan"], n, p=[0.55, 0.35, 0.10])
    contract = np.where(
        rng.random(n) < np.select([plan == "basic", plan == "pro"], [0.25, 0.5], 0.8), "annual", "monthly"
    )
    payment = rng.choice(CATEGORIES["payment_method"], n, p=[0.6, 0.15, 0.25])
    mix = region_mix or {"NSW": 0.32, "VIC": 0.26, "QLD": 0.2, "WA": 0.1, "SA": 0.07, "other": 0.05}
    region = rng.choice(list(mix), n, p=np.array(list(mix.values())) / sum(mix.values()))

    tenure = rng.gamma(2.0, 14.0, n).astype(int).clip(0, 240)
    seats = np.select(
        [plan == "basic", plan == "pro"], [rng.integers(1, 4, n), rng.integers(2, 25, n)], rng.integers(20, 400, n)
    )
    base_price = np.select([plan == "basic", plan == "pro"], [29.0, 79.0], 249.0)
    discount = np.where(
        contract == "annual",
        rng.choice([0, 10, 15, 20], n, p=[0.3, 0.3, 0.25, 0.15]),
        rng.choice([0, 5, 10], n, p=[0.8, 0.15, 0.05]),
    ).astype(float)
    monthly = (base_price * np.sqrt(seats) * (1 - discount / 100) * (1 + price_shift) * rng.lognormal(0, 0.1, n)).round(
        2
    )

    usage_level = np.select([plan == "basic", plan == "pro"], [0.8, 1.0], 1.3) * rng.lognormal(0, 0.45, n)
    logins = rng.poisson(12 * usage_level).astype(int)
    session = (rng.gamma(3, 6, n) * usage_level).round(1).clip(0, 1440)
    tickets = rng.poisson(0.6 + 0.4 * (plan == "enterprise") + 1.2 * (usage_level < 0.6) + ticket_shift).astype(int)
    late = rng.poisson(np.where(payment == "invoice", 0.9, 0.25)).clip(0, 12).astype(int)
    nps = np.clip(np.round(rng.normal(7.4 - 0.6 * tickets - 0.5 * late, 1.8)), 0, 10)
    nps = np.where(rng.random(n) < 0.35, np.nan, nps)  # 35% never answered the survey

    price_pressure = np.log1p(monthly / seats) - np.log1p(base_price * (1 + price_shift) / np.sqrt(seats))
    low_usage = (logins < 4).astype(float)
    signal = (
        0.0
        + 0.7 * (contract == "monthly")
        + concept_shift * (contract == "monthly")
        + 1.6 * np.exp(-tenure / 4.0)  # onboarding cliff: first months are riskiest
        + 0.25 * (tenure > 36) * (contract == "monthly")  # long-tenure monthly users drift away
        + 0.45 * np.minimum(late, 3)  # saturating effect of late payments
        + 0.15 * tickets
        + 1.1 * (tickets >= 3)  # escalation threshold
        + 1.3 * low_usage * (contract == "monthly")  # disengaged + no lock-in
        + 0.4 * low_usage
        - 0.25 * np.log(seats)
        - 0.025 * discount
        + 2.2 * price_pressure * (plan == "basic")
        + 0.9 * price_shift
        - 0.12 * np.nan_to_num(nps - 7, nan=0) * (nps < 7)  # only detractors matter
        + 0.35 * (payment == "invoice")
        + 0.5 * (region == "WA") * (plan == "basic")  # regional competitor
        + rng.normal(0, 0.35, n)
    )
    logit = -3.55 + 1.45 * signal
    churned = (rng.random(n) < _sigmoid(logit)).astype(int)

    month_idx = rng.integers(0, months, n)
    snapshot = (pd.Period(start, "M") + month_idx).astype(str)

    return (
        pd.DataFrame(
            {
                ID_COL: [f"C{seed:03d}-{i:06d}" for i in range(n)],
                TIME_COL: snapshot,
                "tenure_months": tenure,
                "monthly_charges": monthly,
                "num_seats": seats,
                "support_tickets_90d": tickets,
                "avg_session_minutes": session,
                "logins_30d": logins,
                "late_payments_12m": late,
                "discount_pct": discount,
                "nps_score": nps,
                "plan": plan,
                "contract": contract,
                "payment_method": payment,
                "region": region,
                TARGET: churned,
            }
        )
        .sort_values([TIME_COL, ID_COL])
        .reset_index(drop=True)
    )


def load(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    return validate_frame(df)


def time_split(df: pd.DataFrame, test_months: int = 2, val_months: int = 2) -> tuple[pd.DataFrame, ...]:
    """Out-of-time split: train on the past, validate and test on later months (no leakage from the future)."""
    months = sorted(df[TIME_COL].unique())
    if len(months) < test_months + val_months + 1:
        raise ValueError(f"need more than {test_months + val_months} months of data, got {len(months)}")
    test_m = months[-test_months:]
    val_m = months[-(test_months + val_months) : -test_months]
    train = df[~df[TIME_COL].isin(test_m + val_m)]
    return train, df[df[TIME_COL].isin(val_m)], df[df[TIME_COL].isin(test_m)]

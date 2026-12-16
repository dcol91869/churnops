import pandas as pd
import pytest

from churnops.data import generate, time_split
from churnops.schema import FEATURES, TARGET, TIME_COL, CustomerFeatures, SchemaError, validate_frame


def test_generate_is_deterministic():
    pd.testing.assert_frame_equal(generate(n=500, seed=3), generate(n=500, seed=3))


def test_generate_realistic_rates():
    d = generate(n=20_000, seed=5)
    assert 0.08 < d[TARGET].mean() < 0.2
    assert d.loc[d.contract == "monthly", TARGET].mean() > 2 * d.loc[d.contract == "annual", TARGET].mean()


def test_drift_knobs_move_distributions():
    ref, drift = generate(n=5000, seed=1), generate(n=5000, seed=1, price_shift=0.2, ticket_shift=1.0)
    assert drift.monthly_charges.mean() > ref.monthly_charges.mean() * 1.15
    assert drift.support_tickets_90d.mean() > ref.support_tickets_90d.mean() + 0.8


def test_time_split_has_no_future_leakage(df):
    train, val, test = time_split(df)
    assert train[TIME_COL].max() < val[TIME_COL].min() <= val[TIME_COL].max() < test[TIME_COL].min()
    assert len(train) + len(val) + len(test) == len(df)


def test_validate_rejects_bad_frames(df):
    with pytest.raises(SchemaError, match="missing"):
        validate_frame(df.drop(columns=["plan"]))
    bad = df.copy()
    bad.loc[0, "plan"] = "platinum"
    with pytest.raises(SchemaError, match="unknown categories"):
        validate_frame(bad)
    bad = df.copy()
    bad.loc[0, "monthly_charges"] = -5
    with pytest.raises(SchemaError, match="negative"):
        validate_frame(bad)


def test_nps_may_be_missing(df):
    assert validate_frame(df)["nps_score"].isna().any()


def test_request_schema_matches_features():
    assert set(CustomerFeatures.model_fields) == set(FEATURES)

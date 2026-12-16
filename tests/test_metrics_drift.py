import numpy as np
import pytest

from churnops.data import generate
from churnops.metrics import RetentionEconomics, best_threshold, evaluate, expected_calibration_error, net_value
from churnops.monitoring.drift import build_profile, detect, psi, to_markdown


def test_ece_near_zero_when_calibrated():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 50_000)
    y = (rng.uniform(0, 1, p.size) < p).astype(int)
    assert expected_calibration_error(y, p) < 0.01
    assert expected_calibration_error(y, np.clip(p * 0.5, 0, 1)) > 0.2


def test_threshold_maximises_value():
    rng = np.random.default_rng(1)
    p = rng.uniform(0, 1, 5000)
    y = (rng.uniform(0, 1, p.size) < p).astype(int)
    econ = RetentionEconomics()
    t = best_threshold(y, p, econ)
    # break-even: p * tp_value = (1-p) * fp_cost  ->  p = fp / (tp + fp)
    assert t == pytest.approx(econ.fp_cost / (econ.tp_value + econ.fp_cost), abs=0.08)
    assert net_value(y, p, t, econ) >= net_value(y, p, 0.9, econ)


def test_evaluate_keys():
    m = evaluate(np.array([0, 1, 0, 1]), np.array([0.1, 0.9, 0.2, 0.7]), 0.5)
    assert m["roc_auc"] == 1.0 and m["precision_at_threshold"] == 1.0


def test_psi_basics():
    a = np.array([0.25, 0.25, 0.25, 0.25])
    assert psi(a, a) == pytest.approx(0)
    assert psi(a, np.array([0.7, 0.1, 0.1, 0.1])) > 0.25


@pytest.fixture(scope="module")
def profile():
    return build_profile(generate(n=8000, seed=10), np.random.default_rng(0).uniform(0, 0.4, 8000))


def test_no_drift_on_fresh_sample_from_same_distribution(profile):
    rep = detect(profile, generate(n=3000, seed=11))
    assert rep["status"] == "ok", to_markdown(rep)


def test_detects_injected_drift(profile):
    cur = generate(
        n=3000,
        seed=12,
        ticket_shift=1.0,
        region_mix={"NSW": 0.1, "VIC": 0.1, "QLD": 0.1, "WA": 0.5, "SA": 0.1, "other": 0.1},
    )
    rep = detect(profile, cur)
    assert rep["status"] == "alert"
    assert {"support_tickets_90d", "region"} <= set(rep["drifted_features"])


def test_missing_rate_jump_alerts(profile):
    cur = generate(n=3000, seed=13)
    cur["nps_score"] = np.nan
    rep = detect(profile, cur)
    assert next(f for f in rep["features"] if f["feature"] == "nps_score")["status"] == "alert"


def test_insufficient_data(profile):
    assert detect(profile, generate(n=100, seed=14))["status"] == "insufficient_data"

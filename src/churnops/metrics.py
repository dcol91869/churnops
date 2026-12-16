"""Evaluation metrics: discrimination, calibration and business value."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


@dataclass(frozen=True)
class RetentionEconomics:
    """Expected value of contacting a customer flagged as likely to churn.

    benefit of a true positive = customer_value * save_rate - offer_cost
    cost of a false positive   = offer_cost
    Defaults are illustrative; set them from the client's numbers.
    """

    customer_value: float = 600.0  # 90-day gross margin retained if saved
    save_rate: float = 0.30  # share of contacted churners who stay
    offer_cost: float = 50.0  # discount / call cost per contact

    @property
    def tp_value(self) -> float:
        return self.customer_value * self.save_rate - self.offer_cost

    @property
    def fp_cost(self) -> float:
        return self.offer_cost


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 15) -> float:
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    idx = np.digitize(p, edges[1:-1])
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def net_value(y: np.ndarray, p: np.ndarray, threshold: float, econ: RetentionEconomics) -> float:
    flag = p >= threshold
    tp = int((flag & (y == 1)).sum())
    fp = int((flag & (y == 0)).sum())
    return tp * econ.tp_value - fp * econ.fp_cost


def best_threshold(y: np.ndarray, p: np.ndarray, econ: RetentionEconomics) -> float:
    """Threshold that maximises expected net value (searched over observed score quantiles)."""
    candidates = np.unique(np.quantile(p, np.linspace(0.0, 0.995, 400)))
    values = [net_value(y, p, t, econ) for t in candidates]
    return float(candidates[int(np.argmax(values))])


def lift_at(y: np.ndarray, p: np.ndarray, frac: float = 0.1) -> float:
    k = max(1, int(len(p) * frac))
    top = np.argsort(-p)[:k]
    return float(y[top].mean() / max(y.mean(), 1e-12))


def evaluate(
    y: np.ndarray, p: np.ndarray, threshold: float, econ: RetentionEconomics | None = None
) -> dict[str, float]:
    econ = econ or RetentionEconomics()
    y = np.asarray(y)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    flag = p >= threshold
    tp = int((flag & (y == 1)).sum())
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p)),
        "ece": expected_calibration_error(y, p),
        "lift_at_10pct": lift_at(y, p, 0.1),
        "precision_at_threshold": tp / max(int(flag.sum()), 1),
        "recall_at_threshold": tp / max(int(y.sum()), 1),
        "flag_rate": float(flag.mean()),
        "net_value_per_1k_customers": net_value(y, p, threshold, econ) / len(y) * 1000,
        "base_rate": float(y.mean()),
        "n": int(len(y)),
    }

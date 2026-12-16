"""Data and prediction drift detection.

Per feature:
  numeric      PSI over reference-quantile bins + two-sample KS test
  categorical  PSI over categories + chi-square test
  both         change in missing-value rate
Plus PSI on the model's output score (prediction drift), which often moves before labels arrive.

PSI bands (industry convention): < 0.1 stable, 0.1-0.25 moderate shift (warn), > 0.25 major shift (alert).
p-values are reported but not used for alerting on their own: with large samples they flag
trivially small, harmless shifts. PSI measures effect size.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ..schema import CATEGORICAL, CATEGORIES, NUMERIC

EPS = 1e-4
N_BINS = 10
WARN_PSI = 0.1
ALERT_PSI = 0.25


def build_profile(df: pd.DataFrame, scores: np.ndarray | None = None) -> dict[str, Any]:
    """Reference statistics stored with the model bundle and compared against live traffic."""
    prof: dict[str, Any] = {"n": int(len(df)), "numeric": {}, "categorical": {}}
    for c in NUMERIC:
        x = df[c].dropna().to_numpy(dtype=float)
        edges = np.unique(np.quantile(x, np.linspace(0, 1, N_BINS + 1))[1:-1])
        prof["numeric"][c] = {
            "edges": edges.tolist(),
            "dist": _hist(x, edges).tolist(),
            "missing_rate": float(df[c].isna().mean()),
            "sample": np.random.default_rng(0).choice(x, size=min(2000, len(x)), replace=False).round(4).tolist(),
            "mean": float(x.mean()),
        }
    for c in CATEGORICAL:
        vc = df[c].astype(str).value_counts(normalize=True)
        prof["categorical"][c] = {
            "dist": {k: float(vc.get(k, 0.0)) for k in CATEGORIES[c]},
            "missing_rate": float(df[c].isna().mean()),
        }
    if scores is not None:
        edges = np.unique(np.quantile(scores, np.linspace(0, 1, N_BINS + 1))[1:-1])
        prof["score"] = {"edges": edges.tolist(), "dist": _hist(scores, edges).tolist(), "mean": float(np.mean(scores))}
    return prof


def _hist(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(edges, x, side="right")
    counts = np.bincount(idx, minlength=len(edges) + 1).astype(float)
    return counts / max(counts.sum(), 1)


def psi(ref: np.ndarray, cur: np.ndarray) -> float:
    ref = np.clip(np.asarray(ref, float), EPS, None)
    cur = np.clip(np.asarray(cur, float), EPS, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


@dataclass
class FeatureDrift:
    feature: str
    kind: str
    psi: float
    p_value: float | None
    missing_rate_ref: float
    missing_rate_cur: float
    status: str  # ok | warn | alert


def _status(v: float) -> str:
    return "alert" if v > ALERT_PSI else "warn" if v > WARN_PSI else "ok"


def detect(
    profile: dict[str, Any], current: pd.DataFrame, scores: np.ndarray | None = None, min_rows: int = 500
) -> dict[str, Any]:
    if len(current) < min_rows:
        return {"status": "insufficient_data", "n": int(len(current)), "min_rows": min_rows, "features": []}

    out: list[FeatureDrift] = []
    for c, ref in profile["numeric"].items():
        x = current[c].dropna().to_numpy(dtype=float)
        edges = np.asarray(ref["edges"])
        v = psi(np.asarray(ref["dist"]), _hist(x, edges)) if len(x) else float("inf")
        p = float(stats.ks_2samp(np.asarray(ref["sample"]), x).pvalue) if len(x) else None
        miss = float(current[c].isna().mean())
        st = _status(v)
        if abs(miss - ref["missing_rate"]) > 0.1:
            st = "alert"
        out.append(FeatureDrift(c, "numeric", round(v, 4), p, ref["missing_rate"], miss, st))

    for c, ref in profile["categorical"].items():
        vc = current[c].astype(str).value_counts(normalize=True)
        cats = list(ref["dist"])
        r = np.array([ref["dist"][k] for k in cats])
        q = np.array([float(vc.get(k, 0.0)) for k in cats])
        v = psi(r, q)
        counts = np.array([int(current[c].astype(str).eq(k).sum()) for k in cats])
        expected = np.clip(r, EPS, None) / np.clip(r, EPS, None).sum() * counts.sum()
        p = float(stats.chisquare(counts, expected).pvalue) if counts.sum() else None
        miss = float(current[c].isna().mean())
        out.append(FeatureDrift(c, "categorical", round(v, 4), p, ref["missing_rate"], miss, _status(v)))

    result: dict[str, Any] = {"n": int(len(current)), "features": [asdict(f) for f in out]}
    if scores is not None and "score" in profile:
        v = psi(np.asarray(profile["score"]["dist"]), _hist(np.asarray(scores), np.asarray(profile["score"]["edges"])))
        result["prediction"] = {
            "psi": round(v, 4),
            "status": _status(v),
            "mean_ref": profile["score"]["mean"],
            "mean_cur": float(np.mean(scores)),
        }

    statuses = [f.status for f in out] + ([result["prediction"]["status"]] if "prediction" in result else [])
    result["status"] = "alert" if "alert" in statuses else "warn" if "warn" in statuses else "ok"
    result["drifted_features"] = [f.feature for f in out if f.status == "alert"]
    return result


def to_markdown(report: dict[str, Any]) -> str:
    if report["status"] == "insufficient_data":
        return f"**Drift check skipped:** {report['n']} rows < minimum {report['min_rows']}."
    icon = {"ok": "✅", "warn": "⚠️", "alert": "🚨"}
    lines = [
        f"## Drift report: {icon[report['status']]} {report['status'].upper()} (n={report['n']:,})",
        "",
        "| Feature | Type | PSI | p-value | Missing ref→cur | Status |",
        "|---|---|---:|---:|---|---|",
    ]
    for f in sorted(report["features"], key=lambda f: -f["psi"]):
        pv = "–" if f["p_value"] is None else f"{f['p_value']:.2g}"
        lines.append(
            f"| {f['feature']} | {f['kind']} | {f['psi']:.3f} | {pv} | "
            f"{f['missing_rate_ref']:.0%}→{f['missing_rate_cur']:.0%} | {icon[f['status']]} |"
        )
    if "prediction" in report:
        pr = report["prediction"]
        lines += [
            "",
            f"**Prediction drift:** PSI {pr['psi']:.3f} {icon[pr['status']]}; "
            f"mean score {pr['mean_ref']:.3f} → {pr['mean_cur']:.3f}",
        ]
    return "\n".join(lines)


def dumps(report: dict[str, Any]) -> str:
    return json.dumps(report, indent=2, default=float)

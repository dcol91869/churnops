"""Champion/challenger quality gate.

Both models are scored on the SAME, most recent labelled holdout, so the comparison is fair even
when the champion was trained months ago. A challenger is promoted only if every check passes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import pandas as pd

from .metrics import RetentionEconomics, evaluate
from .model import ChurnModel
from .schema import TARGET
from .train import slice_metrics


@dataclass
class GatePolicy:
    min_roc_auc: float = 0.75  # absolute floor regardless of champion
    max_ece: float = 0.03  # calibration: predicted probabilities must mean what they say
    max_pr_auc_drop: float = 0.005  # vs champion
    max_roc_auc_drop: float = 0.005  # vs champion
    max_slice_auc_drop: float = 0.03  # no segment may get materially worse
    min_value_ratio: float = 0.98  # net business value vs champion
    must_beat_baseline: bool = True


@dataclass
class GateResult:
    passed: bool
    checks: list[dict[str, Any]] = field(default_factory=list)
    challenger: dict[str, float] = field(default_factory=dict)
    champion: dict[str, float] | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_markdown(self) -> str:
        head = "✅ **PASS**: challenger may be promoted" if self.passed else "❌ **FAIL**: champion retained"
        rows = [f"| {'✅' if c['ok'] else '❌'} | {c['name']} | {c['detail']} |" for c in self.checks]
        return "\n".join([f"## Quality gate: {head}", "", "| | Check | Detail |", "|---|---|---|", *rows])


def compare(
    challenger: ChurnModel,
    holdout: pd.DataFrame,
    champion: ChurnModel | None = None,
    baseline: dict[str, float] | None = None,
    policy: GatePolicy | None = None,
    econ: RetentionEconomics | None = None,
) -> GateResult:
    policy = policy or GatePolicy()
    y = holdout[TARGET].to_numpy()
    pc = challenger.predict_proba(holdout)
    mc = evaluate(y, pc, challenger.threshold, econ)
    checks: list[dict[str, Any]] = []

    def check(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    check("ROC-AUC floor", mc["roc_auc"] >= policy.min_roc_auc, f"{mc['roc_auc']:.4f} ≥ {policy.min_roc_auc}")
    check("Calibration (ECE)", mc["ece"] <= policy.max_ece, f"{mc['ece']:.4f} ≤ {policy.max_ece}")
    if baseline and policy.must_beat_baseline:
        check(
            "Beats logistic baseline (PR-AUC)",
            mc["pr_auc"] > baseline["pr_auc"],
            f"{mc['pr_auc']:.4f} > {baseline['pr_auc']:.4f}",
        )

    mch = None
    if champion is not None:
        pch = champion.predict_proba(holdout)
        mch = evaluate(y, pch, champion.threshold, econ)
        check(
            "PR-AUC vs champion",
            mc["pr_auc"] >= mch["pr_auc"] - policy.max_pr_auc_drop,
            f"{mc['pr_auc']:.4f} vs {mch['pr_auc']:.4f} (tolerance {policy.max_pr_auc_drop})",
        )
        check(
            "ROC-AUC vs champion",
            mc["roc_auc"] >= mch["roc_auc"] - policy.max_roc_auc_drop,
            f"{mc['roc_auc']:.4f} vs {mch['roc_auc']:.4f} (tolerance {policy.max_roc_auc_drop})",
        )
        vc, vh = mc["net_value_per_1k_customers"], mch["net_value_per_1k_customers"]
        ok = vc >= vh * policy.min_value_ratio if vh > 0 else vc >= vh
        check("Net value vs champion", ok, f"${vc:,.0f} vs ${vh:,.0f} per 1k customers")
        sc, sh = slice_metrics(holdout, pc), slice_metrics(holdout, pch)
        worst = min(
            ((k, sc[k]["roc_auc"] - sh[k]["roc_auc"]) for k in sc if k in sh), key=lambda kv: kv[1], default=(None, 0.0)
        )
        check(
            "No slice regression",
            worst[1] >= -policy.max_slice_auc_drop,
            f"worst slice {worst[0]}: Δ ROC-AUC {worst[1]:+.4f} (limit -{policy.max_slice_auc_drop})",
        )
    else:
        check("Champion comparison", True, "no champion registered: first model")

    rnd = lambda m: {k: round(float(v), 5) for k, v in m.items()}  # noqa: E731
    return GateResult(
        passed=all(c["ok"] for c in checks), checks=checks, challenger=rnd(mc), champion=rnd(mch) if mch else None
    )


__all__ = ["GatePolicy", "GateResult", "compare"]

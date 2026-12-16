"""Training pipeline: validate → out-of-time split → Optuna tuning → refit → calibrate → threshold →
evaluate (vs baseline, per slice) → log to MLflow → write a deployable bundle.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import time_split
from .metrics import RetentionEconomics, best_threshold, evaluate
from .model import ChurnModel, ModelMetadata, save_bundle
from .monitoring.drift import build_profile
from .schema import CATEGORICAL, FEATURES, NUMERIC, TARGET, validate_frame

log = logging.getLogger("churnops.train")
optuna.logging.set_verbosity(optuna.logging.WARNING)
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("DO_NOT_TRACK", "true")
os.environ.setdefault("MLFLOW_LOGGING_LEVEL", "WARNING")

SLICES = ["plan", "contract", "region"]


def fingerprint(df: pd.DataFrame) -> str:
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=False).values.tobytes()).hexdigest()[:16]


def git_sha() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
        )
    except Exception:
        return os.environ.get("GITHUB_SHA", "unknown")[:12]


def _lgb_data(df: pd.DataFrame, ref: lgb.Dataset | None = None) -> lgb.Dataset:
    return lgb.Dataset(
        df[FEATURES],
        label=df[TARGET],
        categorical_feature=CATEGORICAL,
        reference=ref,
        free_raw_data=False,
        params={"feature_pre_filter": False},
    )


def tune(train: pd.DataFrame, val: pd.DataFrame, n_trials: int, seed: int) -> tuple[dict, int, float]:
    dtrain, dval = _lgb_data(train), None
    dval = _lgb_data(val, dtrain)
    pos_weight = (1 - train[TARGET].mean()) / train[TARGET].mean()

    def objective(trial: optuna.Trial) -> float:
        params = {
            "objective": "binary",
            "metric": "average_precision",
            "verbosity": -1,
            "seed": seed,
            "deterministic": True,
            "num_threads": 2,
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 8, 96, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 300, log=True),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
            "bagging_freq": 1,
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 30.0, log=True),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, pos_weight),
            "cat_smooth": trial.suggest_float("cat_smooth", 1.0, 50.0, log=True),
        }
        booster = lgb.train(
            params, dtrain, num_boost_round=2000, valid_sets=[dval], callbacks=[lgb.early_stopping(50, verbose=False)]
        )
        trial.set_user_attr("best_iteration", booster.best_iteration)
        return booster.best_score["valid_0"]["average_precision"]

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=5),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best = {
        **study.best_params,
        "objective": "binary",
        "verbosity": -1,
        "seed": seed,
        "deterministic": True,
        "num_threads": 2,
        "bagging_freq": 1,
    }
    return best, int(study.best_trial.user_attrs["best_iteration"]), float(study.best_value)


def baseline(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, float]:
    """Regularised logistic regression: the bar the boosted model has to clear to justify its complexity."""
    pre = ColumnTransformer(
        [
            ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]
    )
    clf = make_pipeline(pre, LogisticRegression(max_iter=2000, C=0.5))
    clf.fit(train[FEATURES].astype({c: str for c in CATEGORICAL}), train[TARGET])
    p = clf.predict_proba(test[FEATURES].astype({c: str for c in CATEGORICAL}))[:, 1]
    return {"roc_auc": float(roc_auc_score(test[TARGET], p)), "pr_auc": float(average_precision_score(test[TARGET], p))}


def slice_metrics(df: pd.DataFrame, p: np.ndarray, min_n: int = 200, min_pos: int = 30) -> dict[str, dict[str, float]]:
    """ROC-AUC per segment. Segments with too few churners are skipped: their AUC is mostly noise."""
    out: dict[str, dict[str, float]] = {}
    for col in SLICES:
        for val, idx in df.groupby(col, observed=True).indices.items():
            y = df[TARGET].to_numpy()[idx]
            if len(idx) >= min_n and min_pos <= y.sum() < len(y):
                out[f"{col}={val}"] = {
                    "roc_auc": float(roc_auc_score(y, p[idx])),
                    "n": int(len(idx)),
                    "base_rate": float(y.mean()),
                }
    return out


def _plots(outdir: Path, booster: lgb.Booster, y: np.ndarray, p: np.ndarray) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.calibration import calibration_curve
    from sklearn.metrics import precision_recall_curve

    paths = []
    imp = pd.Series(booster.feature_importance("gain"), index=booster.feature_name()).sort_values()
    fig, ax = plt.subplots(figsize=(6, 4.5))
    imp.plot.barh(ax=ax, color="#2a9d8f")
    ax.set_title("Feature importance (gain)")
    fig.tight_layout()
    paths.append(outdir / "feature_importance.png")
    fig.savefig(paths[-1], dpi=120)

    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    frac, mean = calibration_curve(y, p, n_bins=12, strategy="quantile")
    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.plot(mean, frac, "o-", color="#e76f51")
    ax.set(xlabel="Predicted probability", ylabel="Observed churn rate", title="Calibration (test)")
    fig.tight_layout()
    paths.append(outdir / "calibration.png")
    fig.savefig(paths[-1], dpi=120)

    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    pr, rc, _ = precision_recall_curve(y, p)
    ax.plot(rc, pr, color="#264653")
    ax.axhline(y.mean(), ls="--", color="grey", label="base rate")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision-recall (test)")
    ax.legend()
    fig.tight_layout()
    paths.append(outdir / "precision_recall.png")
    fig.savefig(paths[-1], dpi=120)
    plt.close("all")
    return paths


def run(
    df: pd.DataFrame,
    out_dir: Path,
    n_trials: int = 30,
    seed: int = 42,
    version: str = "dev",
    econ: RetentionEconomics | None = None,
    use_mlflow: bool = True,
) -> ModelMetadata:
    econ = econ or RetentionEconomics()
    df = validate_frame(df)
    train, val, test = time_split(df)
    log.info("split: train=%d val=%d test=%d", len(train), len(val), len(test))

    params, n_iter, val_ap = tune(train, val, n_trials, seed)
    # Refit on train only; val is reserved for calibration + threshold so test stays untouched.
    booster = lgb.train(params, _lgb_data(train), num_boost_round=max(n_iter, 10))

    raw_val = booster.predict(val[FEATURES])
    calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(raw_val, val[TARGET])
    p_val = calibrator.predict(raw_val)
    threshold = best_threshold(val[TARGET].to_numpy(), p_val, econ)

    model = ChurnModel(booster, calibrator, threshold)
    p_test = model.predict_proba(test)
    metrics = evaluate(test[TARGET].to_numpy(), p_test, threshold, econ)
    base = baseline(train, test)
    slices = slice_metrics(test, p_test)

    meta = ModelMetadata(
        version=version,
        trained_at=datetime.now(UTC).isoformat(timespec="seconds"),
        git_sha=git_sha(),
        data_fingerprint=fingerprint(df),
        features=FEATURES,
        params={**params, "num_boost_round": n_iter, "val_pr_auc_tuning": round(val_ap, 4), "n_trials": n_trials},
        threshold=round(threshold, 5),
        metrics={k: round(v, 5) for k, v in metrics.items()},
        baseline_metrics={k: round(v, 5) for k, v in base.items()},
        slice_metrics={k: {m: round(x, 4) for m, x in v.items()} for k, v in slices.items()},
    )
    profile = build_profile(train, model.predict_proba(train))

    if use_mlflow:
        meta.mlflow_run_id = _log_mlflow(meta, booster, test[TARGET].to_numpy(), p_test)
    save_bundle(out_dir, model, meta, profile)
    log.info("test metrics: %s", json.dumps(meta.metrics))
    return meta


def _log_mlflow(meta: ModelMetadata, booster: lgb.Booster, y: np.ndarray, p: np.ndarray) -> str:
    import mlflow

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(os.environ.get("MLFLOW_EXPERIMENT", "churn"))
    with mlflow.start_run(run_name=f"train-{meta.version}") as run:
        mlflow.set_tags({"git_sha": meta.git_sha, "data_fingerprint": meta.data_fingerprint})
        mlflow.log_params(meta.params)
        mlflow.log_metrics({f"test_{k}": v for k, v in meta.metrics.items()})
        mlflow.log_metrics({f"baseline_{k}": v for k, v in meta.baseline_metrics.items()})
        mlflow.log_metric("threshold", meta.threshold)
        with tempfile.TemporaryDirectory() as tmp:
            for path in _plots(Path(tmp), booster, y, p):
                mlflow.log_artifact(str(path), "plots")
            (Path(tmp) / "slice_metrics.json").write_text(json.dumps(meta.slice_metrics, indent=2))
            mlflow.log_artifact(str(Path(tmp) / "slice_metrics.json"))
        return run.info.run_id

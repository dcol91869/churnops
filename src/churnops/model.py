"""The deployable model bundle: LightGBM + isotonic calibration + decision threshold + metadata.

Everything needed to score is inside one versioned directory, so the exact artefact that passed the
quality gate is the one that ships (no re-training or re-fitting at deploy time).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from .schema import FEATURES, validate_frame

BUNDLE_MODEL = "model.joblib"
BUNDLE_META = "metadata.json"
BUNDLE_PROFILE = "reference_profile.json"


@dataclass
class ModelMetadata:
    version: str
    trained_at: str
    git_sha: str
    data_fingerprint: str
    features: list[str]
    params: dict[str, Any]
    threshold: float
    metrics: dict[str, float]
    baseline_metrics: dict[str, float] = field(default_factory=dict)
    slice_metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    mlflow_run_id: str | None = None


class ChurnModel:
    def __init__(self, booster: lgb.Booster, calibrator: IsotonicRegression, threshold: float):
        self.booster = booster
        self.calibrator = calibrator
        self.threshold = threshold

    def raw_score(self, X: pd.DataFrame) -> np.ndarray:
        return self.booster.predict(X[FEATURES])

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        # Isotonic steps can hit exactly 0 or 1; nobody is certain to churn or to stay.
        return np.clip(self.calibrator.predict(self.raw_score(X)), 0.001, 0.999)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X) >= self.threshold).astype(int)

    def score_records(self, records: list[dict[str, Any]]) -> np.ndarray:
        df = validate_frame(pd.DataFrame.from_records(records), require_target=False)
        return self.predict_proba(df)


def save_bundle(path: Path, model: ChurnModel, meta: ModelMetadata, profile: dict[str, Any]) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path / BUNDLE_MODEL)
    (path / BUNDLE_META).write_text(json.dumps(asdict(meta), indent=2))
    (path / BUNDLE_PROFILE).write_text(json.dumps(profile, indent=2))
    return path


def load_bundle(path: str | Path) -> tuple[ChurnModel, ModelMetadata, dict[str, Any]]:
    path = Path(path)
    model = joblib.load(path / BUNDLE_MODEL)
    meta = ModelMetadata(**json.loads((path / BUNDLE_META).read_text()))
    profile = json.loads((path / BUNDLE_PROFILE).read_text())
    return model, meta, profile

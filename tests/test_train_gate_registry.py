import json

import numpy as np
import pytest

from churnops.data import time_split
from churnops.gate import compare
from churnops.model import ChurnModel, load_bundle
from churnops.registry import Registry, RegistryError
from churnops.schema import validate_frame


def test_bundle_contents_and_quality(bundle):
    path, meta = bundle
    assert {p.name for p in path.iterdir()} == {"model.joblib", "metadata.json", "reference_profile.json"}
    assert meta.metrics["roc_auc"] > 0.78
    assert meta.metrics["ece"] < 0.04
    assert meta.metrics["pr_auc"] > meta.baseline_metrics["pr_auc"]  # boosted model must beat the baseline
    assert 0 < meta.threshold < 1
    assert json.loads((path / "metadata.json").read_text())["data_fingerprint"] == meta.data_fingerprint


def test_probabilities_are_bounded(bundle, df):
    model, _, _ = load_bundle(bundle[0])
    p = model.predict_proba(validate_frame(df))
    assert p.min() >= 0.001 and p.max() <= 0.999


def test_gate_passes_first_model(bundle, df):
    model, meta, _ = load_bundle(bundle[0])
    res = compare(model, time_split(validate_frame(df))[2], baseline=meta.baseline_metrics)
    assert res.passed, res.to_markdown()


class _Shuffled(ChurnModel):
    """A deliberately broken challenger: right probabilities, wrong customers."""

    def __init__(self, inner):
        super().__init__(inner.booster, inner.calibrator, inner.threshold)

    def predict_proba(self, X):
        return np.random.default_rng(0).permutation(super().predict_proba(X))


def test_gate_blocks_regression(bundle, df):
    champion, meta, _ = load_bundle(bundle[0])
    res = compare(_Shuffled(champion), time_split(validate_frame(df))[2], champion, baseline=meta.baseline_metrics)
    assert not res.passed
    failed = {c["name"] for c in res.checks if not c["ok"]}
    assert {"ROC-AUC floor", "PR-AUC vs champion"} <= failed


def test_registry_promote_and_rollback(tmp_path, bundle):
    reg = Registry(tmp_path / "reg")
    v1, v2 = reg.register(bundle[0]), reg.register(bundle[0])
    assert (v1, v2) == ("v0001", "v0002")
    reg.promote(v1)
    reg.promote(v2)
    assert reg.resolve("champion") == "v0002"
    assert reg.rollback("test") == "v0001"
    assert reg.aliases() == {"champion": "v0001", "previous_champion": "v0002"}
    events = [json.loads(line)["event"] for line in (tmp_path / "reg" / "history.jsonl").read_text().splitlines()]
    assert events == ["register", "register", "promote", "promote", "rollback"]
    with pytest.raises(RegistryError):
        reg.register(bundle[0], "v0001")
    with pytest.raises(RegistryError):
        reg.path("nope")

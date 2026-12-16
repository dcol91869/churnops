import os

import pytest

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from churnops.data import generate  # noqa: E402


@pytest.fixture(scope="session")
def df():
    return generate(n=8000, months=8, seed=1)


@pytest.fixture(scope="session")
def bundle(tmp_path_factory, df):
    from churnops.train import run

    out = tmp_path_factory.mktemp("bundle") / "b"
    meta = run(df, out, n_trials=4, seed=1, version="v0001", use_mlflow=False)
    return out, meta

"""churnops command line.

churnops generate --out data/train.parquet [--drift]
churnops train    --data data/train.parquet --registry registry --trials 30
churnops gate     --registry registry --candidate v0002 --data data/latest.parquet [--promote]
churnops promote  --registry registry --version v0002
churnops rollback --registry registry --reason "..."
churnops serve    --registry registry [--ref champion]
churnops monitor  --registry registry --data predictions.parquet [--fail-on alert]
churnops export   --registry registry --ref champion --out build/model   # for the Docker build
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd

from .data import generate, load, time_split
from .gate import compare
from .metrics import evaluate
from .model import load_bundle
from .monitoring.drift import detect, dumps, to_markdown
from .registry import Registry
from .schema import FEATURES, TARGET, validate_frame

log = logging.getLogger("churnops")


def _write_summary(md: str) -> None:
    """Append to the GitHub Actions job summary when running in CI."""
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a") as fh:
            fh.write(md + "\n\n")


def cmd_generate(a) -> int:
    kw = (
        dict(
            price_shift=0.15,
            ticket_shift=0.8,
            region_mix={"NSW": 0.2, "VIC": 0.2, "QLD": 0.2, "WA": 0.25, "SA": 0.1, "other": 0.05},
            concept_shift=0.6,
        )
        if a.drift
        else {}
    )
    df = generate(n=a.n, months=a.months, seed=a.seed, start=a.start, **kw)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False) if a.out.endswith(".parquet") else df.to_csv(a.out, index=False)
    print(f"wrote {len(df):,} rows ({df['churned_90d'].mean():.1%} churn) to {a.out}")
    return 0


def cmd_train(a) -> int:
    from .train import run

    reg = Registry(a.registry)
    version = reg.next_version()
    with tempfile.TemporaryDirectory() as tmp:
        meta = run(
            load(a.data),
            Path(tmp) / "bundle",
            n_trials=a.trials,
            seed=a.seed,
            version=version,
            use_mlflow=not a.no_mlflow,
        )
        reg.register(Path(tmp) / "bundle", version)
    print(
        json.dumps(
            {
                "version": version,
                "metrics": meta.metrics,
                "baseline": meta.baseline_metrics,
                "threshold": meta.threshold,
                "mlflow_run_id": meta.mlflow_run_id,
            },
            indent=2,
        )
    )
    _write_summary(
        f"### Trained `{version}`\n\n| metric | model | logistic baseline |\n|---|---:|---:|\n"
        + "\n".join(
            f"| {k} | {meta.metrics[k]:.4f} | {meta.baseline_metrics.get(k, float('nan')):.4f} |"
            for k in ("roc_auc", "pr_auc")
        )
        + f"\n| ECE | {meta.metrics['ece']:.4f} | |\n| lift@10% | {meta.metrics['lift_at_10pct']:.2f}× | |"
    )
    if a.output_version:
        Path(a.output_version).write_text(version)
    return 0


def cmd_gate(a) -> int:
    reg = Registry(a.registry)
    cand_v = reg.resolve(a.candidate)
    challenger, cmeta, _ = load_bundle(reg.path(cand_v))
    champion = None
    champ_v = reg.aliases().get("champion")
    if champ_v and champ_v != cand_v:
        champion, _, _ = load_bundle(reg.path(champ_v))
    df = load(a.data)
    _, _, holdout = time_split(df)
    res = compare(challenger, holdout, champion, baseline=cmeta.baseline_metrics)
    md = res.to_markdown() + f"\n\nChallenger `{cand_v}` vs champion `{champ_v or 'none'}`"
    print(md)
    _write_summary(md)
    if a.report:
        Path(a.report).write_text(json.dumps(res.as_dict(), indent=2))
    if res.passed and a.promote:
        reg.promote(cand_v, reason="passed quality gate")
        print(f"promoted {cand_v} to champion")
    return 0 if res.passed else 1


def cmd_promote(a) -> int:
    Registry(a.registry).promote(a.version, reason=a.reason or "manual")
    print(f"champion -> {a.version}")
    return 0


def cmd_rollback(a) -> int:
    v = Registry(a.registry).rollback(reason=a.reason)
    print(f"rolled back: champion -> {v}")
    return 0


def cmd_export(a) -> int:
    src = Registry(a.registry).path(a.ref)
    if Path(a.out).exists():
        shutil.rmtree(a.out)
    shutil.copytree(src, a.out)
    print(f"exported {src.name} to {a.out}")
    return 0


def cmd_serve(a) -> int:
    import uvicorn

    from .serving.app import create_app

    path = Registry(a.registry).path(a.ref) if a.registry else Path(a.model_dir)
    uvicorn.run(create_app(str(path)), host=a.host, port=a.port)
    return 0


def cmd_monitor(a) -> int:
    reg = Registry(a.registry)
    model, meta, profile = load_bundle(reg.path(a.ref))
    path = Path(a.data)
    if path.suffix == ".jsonl":  # prediction log lines exported from Cloud Logging / BigQuery
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        rows = [r.get("jsonPayload", r) for r in rows]
        df = pd.DataFrame([r["features"] for r in rows if r.get("event") == "prediction"])
    else:
        df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    labels = df[TARGET].astype(int).to_numpy() if TARGET in df.columns else None
    df = validate_frame(df[FEATURES], require_target=False)
    scores = model.predict_proba(df)
    report = detect(profile, df, scores, min_rows=a.min_rows)
    report["model_version"] = meta.version
    if labels is not None and len(df) >= a.min_rows:
        # Labels arrive ~90 days late. When they do, check for concept drift directly.
        live = evaluate(labels, scores, model.threshold)
        drop = meta.metrics["roc_auc"] - live["roc_auc"]
        # Concept drift often breaks calibration before ranking: check both.
        status = "alert" if drop > a.max_auc_drop or live["ece"] > a.max_ece else "ok"
        report["performance"] = {
            "roc_auc_reference": meta.metrics["roc_auc"],
            "roc_auc_live": round(live["roc_auc"], 4),
            "ece_live": round(live["ece"], 4),
            "base_rate_live": round(live["base_rate"], 4),
            "status": status,
        }
        if status == "alert":
            report["status"] = "alert"
    md = to_markdown(report)
    if "performance" in report:
        pf = report["performance"]
        md += (
            f"\n\n**Live performance (labelled):** ROC-AUC {pf['roc_auc_reference']:.3f} → {pf['roc_auc_live']:.3f}, "
            f"ECE {pf['ece_live']:.3f}, churn rate {pf['base_rate_live']:.1%} "
            f"{'🚨 retrain' if pf['status'] == 'alert' else '✅'}"
        )
    print(md)
    _write_summary(md)
    if a.report:
        Path(a.report).write_text(dumps(report))
    levels = {"never": 99, "alert": 2, "warn": 1}
    rank = {"ok": 0, "insufficient_data": 0, "warn": 1, "alert": 2}[report["status"]]
    return 2 if rank >= levels[a.fail_on] else 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("alembic", "mlflow", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    ap = argparse.ArgumentParser(prog="churnops")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("generate", help="write synthetic training / drifted data")
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=20_000)
    p.add_argument("--months", type=int, default=12)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--start", default="2025-01")
    p.add_argument("--drift", action="store_true")
    p.set_defaults(fn=cmd_generate)

    p = sub.add_parser("train", help="tune, train, calibrate, evaluate and register a model")
    p.add_argument("--data", required=True)
    p.add_argument("--registry", default="registry")
    p.add_argument("--trials", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-mlflow", action="store_true")
    p.add_argument("--output-version")
    p.set_defaults(fn=cmd_train)

    p = sub.add_parser("gate", help="champion/challenger quality gate")
    p.add_argument("--registry", default="registry")
    p.add_argument("--candidate", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--promote", action="store_true")
    p.add_argument("--report")
    p.set_defaults(fn=cmd_gate)

    p = sub.add_parser("promote")
    p.add_argument("--registry", default="registry")
    p.add_argument("--version", required=True)
    p.add_argument("--reason")
    p.set_defaults(fn=cmd_promote)

    p = sub.add_parser("rollback")
    p.add_argument("--registry", default="registry")
    p.add_argument("--reason", required=True)
    p.set_defaults(fn=cmd_rollback)

    p = sub.add_parser("export", help="copy a registered bundle out (e.g. into the Docker build context)")
    p.add_argument("--registry", default="registry")
    p.add_argument("--ref", default="champion")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_export)

    p = sub.add_parser("serve")
    p.add_argument("--registry")
    p.add_argument("--ref", default="champion")
    p.add_argument("--model-dir", default="build/model")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.set_defaults(fn=cmd_serve)

    p = sub.add_parser("monitor", help="drift check of live inputs against the training profile")
    p.add_argument("--registry", default="registry")
    p.add_argument("--ref", default="champion")
    p.add_argument("--data", required=True)
    p.add_argument("--report")
    p.add_argument("--min-rows", type=int, default=500)
    p.add_argument("--max-auc-drop", type=float, default=0.05)
    p.add_argument("--max-ece", type=float, default=0.05)
    p.add_argument("--fail-on", choices=["alert", "warn", "never"], default="alert")
    p.set_defaults(fn=cmd_monitor)

    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())

"""Minimal model registry with aliases (champion / challenger) and one-command rollback.

Layout (local directory, mirrored to a versioned GCS bucket in production):

    registry/
      versions/v0001/{model.joblib, metadata.json, reference_profile.json}
      versions/v0002/...
      aliases.json      {"champion": "v0002", "previous_champion": "v0001"}
      history.jsonl     append-only log of every promotion / rollback

MLflow tracks *experiments*; this registry tracks *what is deployable*. Keeping the deployable
registry as plain files means the serving container needs no MLflow server at runtime.
"""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path


class RegistryError(RuntimeError):
    pass


class Registry:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        (self.root / "versions").mkdir(parents=True, exist_ok=True)

    @property
    def _aliases_path(self) -> Path:
        return self.root / "aliases.json"

    def aliases(self) -> dict[str, str]:
        return json.loads(self._aliases_path.read_text()) if self._aliases_path.exists() else {}

    def _write_aliases(self, a: dict[str, str]) -> None:
        tmp = self._aliases_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(a, indent=2))
        tmp.replace(self._aliases_path)  # atomic on POSIX

    def _log(self, event: str, **kw) -> None:
        with (self.root / "history.jsonl").open("a") as fh:
            fh.write(json.dumps({"ts": datetime.now(UTC).isoformat(), "event": event, **kw}) + "\n")

    def versions(self) -> list[str]:
        return sorted(p.name for p in (self.root / "versions").iterdir() if p.is_dir())

    def next_version(self) -> str:
        v = self.versions()
        return f"v{(int(v[-1][1:]) + 1) if v else 1:04d}"

    def register(self, bundle_dir: Path, version: str | None = None) -> str:
        version = version or self.next_version()
        dest = self.root / "versions" / version
        if dest.exists():
            raise RegistryError(f"{version} already registered")
        shutil.copytree(bundle_dir, dest)
        self._log("register", version=version)
        return version

    def path(self, ref: str) -> Path:
        """Resolve a version ('v0003') or alias ('champion') to a bundle directory."""
        version = self.aliases().get(ref, ref)
        p = self.root / "versions" / version
        if not p.exists():
            raise RegistryError(f"unknown model reference {ref!r}")
        return p

    def resolve(self, ref: str) -> str:
        return self.path(ref).name

    def promote(self, version: str, reason: str = "") -> None:
        self.path(version)
        a = self.aliases()
        if a.get("champion") == version:
            return
        if "champion" in a:
            a["previous_champion"] = a["champion"]
        a["champion"] = version
        self._write_aliases(a)
        self._log("promote", version=version, previous=a.get("previous_champion"), reason=reason)

    def rollback(self, reason: str = "") -> str:
        a = self.aliases()
        prev = a.get("previous_champion")
        if not prev:
            raise RegistryError("no previous champion to roll back to")
        a["champion"], a["previous_champion"] = prev, a["champion"]
        self._write_aliases(a)
        self._log("rollback", version=prev, reason=reason)
        return prev

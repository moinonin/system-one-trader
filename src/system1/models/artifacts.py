"""Model artifact discovery, manifests, and checksums (Spec §10.3)."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]


@dataclass
class ArtifactManifest:
    name: str
    version: str
    feature_version: str
    model_dir: str
    entry_features: list[str] = field(default_factory=list)
    position_features: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    checksum: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "feature_version": self.feature_version,
            "model_dir": self.model_dir,
            "entry_features": self.entry_features,
            "position_features": self.position_features,
            "metrics": self.metrics,
            "checksum": self.checksum,
        }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(model_dir: str | Path) -> ArtifactManifest:
    path = Path(model_dir)
    manifest_path = path / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"manifest.json not found in {path}")
    data = json.loads(manifest_path.read_text())
    artifact = path / "artifact.pkl"
    metadata = data.get("metadata") or {}
    metrics = data.get("metrics") or metadata.get("metrics") or dict(metadata)
    return ArtifactManifest(
        name=data.get("model_name", "system1"),
        version=data.get("model_version", "1.0.0"),
        feature_version=data.get("feature_version", "1.0.0"),
        model_dir=str(path),
        entry_features=list(data.get("entry_features", [])),
        position_features=list(data.get("position_features", [])),
        metrics=dict(metrics),
        checksum=sha256_file(artifact) if artifact.is_file() else None,
    )


def discover_artifacts(models_root: str | Path | None = None) -> list[ArtifactManifest]:
    root = Path(models_root) if models_root else REPO_ROOT / "models"
    if not root.is_dir():
        return []
    manifests: list[ArtifactManifest] = []
    used: set[tuple[str, str]] = set()
    for child in sorted(root.iterdir()):
        if child.is_dir() and (child / "manifest.json").is_file():
            try:
                manifest = read_manifest(child)
            except (OSError, ValueError):
                continue
            # Shipped artifacts all declare ("trader-s1", "1.0.0"). Disambiguate
            # duplicates with the directory name so sync() cannot overwrite them.
            if (manifest.name, manifest.version) in used:
                candidate = child.name
                suffix = 2
                while (manifest.name, candidate) in used:
                    candidate = f"{child.name}-{suffix}"
                    suffix += 1
                manifest.version = candidate
            used.add((manifest.name, manifest.version))
            manifests.append(manifest)
    return manifests


def verify_artifact(model_dir: str | Path, expected_checksum: str | None = None) -> bool:
    path = Path(model_dir) / "artifact.pkl"
    if not path.is_file():
        return False
    if expected_checksum is None:
        return True
    return sha256_file(path) == expected_checksum


__all__ = [
    "ArtifactManifest",
    "discover_artifacts",
    "read_manifest",
    "sha256_file",
    "verify_artifact",
]

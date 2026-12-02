import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_revision_manifest_contains_only_present_revision_artifacts() -> None:
    manifest = json.loads((ROOT / "artifacts/revision/audits/run_manifest.json").read_text())
    assert manifest["component_ids"] == [f"S{i}" for i in range(1, 7)]
    assert manifest["artifact_count"] == len(manifest["artifacts"])
    assert manifest["artifact_count"] > 20
    for row in manifest["artifacts"]:
        path = (ROOT / row["path"]).resolve()
        assert path.is_relative_to((ROOT / "artifacts/revision").resolve())
        assert digest(path) == row["sha256"]


def test_resolution_sweep_is_not_regenerated() -> None:
    root = ROOT / "artifacts/revision"
    assert not any("resolution_scaling" in path.name for path in root.rglob("*"))
    assert (root / "figures/classification_fixed_n_224.pdf").is_file()

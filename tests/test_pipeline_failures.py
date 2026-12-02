"""Regression checks for failed runs and the artifact deletion boundary."""

import csv
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest

from microbmt_analysis.validation import ValidationError


ROOT = Path(__file__).resolve().parents[1]


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def release_copy(tmp_path):
    for name in ("data", "expected", "artifacts", "config", "deployment"):
        shutil.copytree(ROOT / name, tmp_path / name)
    return tmp_path


def corrupt_measurement(repo_root: Path) -> None:
    with (repo_root / "data/manifest.csv").open(newline="") as handle:
        first = next(csv.DictReader(handle))
    with (repo_root / first["public_path"]).open("a") as handle:
        handle.write("\n")


@pytest.mark.parametrize("corruption", ["measurement", "figure"])
def test_failed_verification_replaces_previous_pass(release_copy, monkeypatch, corruption):
    verifier = load_script("verify_artifacts")
    monkeypatch.setattr(verifier, "REPO_ROOT", release_copy)
    audit_dir = release_copy / "artifacts/revision/audits"
    (audit_dir / "verification_results.json").write_text('{"status": "PASS"}')
    (audit_dir / "verification_report.md").write_text("Overall status: **PASS**")
    if corruption == "measurement":
        corrupt_measurement(release_copy)
    else:
        (release_copy / "artifacts/revision/figures/classification_fixed_n_224.pdf").unlink()

    assert verifier.main() == 1

    report = json.loads((audit_dir / "verification_results.json").read_text())
    assert report["status"] == "FAIL"
    assert ("row count" if corruption == "measurement" else "classification_fixed_n_224.pdf") in report["error"]
    assert "**FAIL**" in (audit_dir / "verification_report.md").read_text()
    assert "**PASS**" not in (audit_dir / "verification_report.md").read_text()


@pytest.mark.parametrize("manifest", ["deployment", "artifacts"])
def test_manifest_requires_every_packaged_file(release_copy, monkeypatch, manifest):
    verifier = load_script("verify_artifacts")
    monkeypatch.setattr(verifier, "REPO_ROOT", release_copy)
    if manifest == "deployment":
        path = release_copy / "deployment/source_manifest.csv"
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        path.write_text("".join(lines[:-1]), encoding="utf-8")
        check = verifier.validate_deployment_sources
    else:
        path = release_copy / "artifacts/revision/audits/run_manifest.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["artifacts"].pop()
        data["artifact_count"] -= 1
        path.write_text(json.dumps(data), encoding="utf-8")
        check = verifier.validate_run_manifest
    with pytest.raises(verifier.VerificationError, match="coverage mismatch"):
        check()


def test_failed_reproduction_invalidates_previous_run_claims(release_copy, monkeypatch):
    reproduction = load_script("reproduce_all")
    monkeypatch.setattr(reproduction, "REPO_ROOT", release_copy)
    monkeypatch.setattr(sys, "argv", ["reproduce_all.py"])
    monkeypatch.chdir(release_copy)
    corrupt_measurement(release_copy)

    with pytest.raises(ValidationError, match="row count"):
        reproduction.main()

    for name in ("input_validation.json", "run_manifest.json", "verification_results.json", "verification_report.md"):
        assert not (release_copy / "artifacts/revision/audits" / name).exists()


def test_clean_preserves_reference_snapshots_and_refuses_external_symlinks(tmp_path, monkeypatch):
    reproduction = load_script("reproduce_all")
    repo_root = tmp_path / "release"
    repo_root.mkdir()
    monkeypatch.setattr(reproduction, "REPO_ROOT", repo_root)
    reference = repo_root / "expected/typography_review/review.md"
    reference.parent.mkdir(parents=True)
    reference.write_text("review snapshot")
    historical = repo_root / "artifacts/derived/preserved.csv"
    historical.parent.mkdir(parents=True)
    historical.write_text("measurement,value\noriginal,1\n")
    reproduction.clean_artifacts()
    assert historical.read_text() == "measurement,value\noriginal,1\n"
    assert reference.read_text() == "review snapshot"

    shutil.rmtree(repo_root / "artifacts")
    external = tmp_path / "external"
    external.mkdir()
    sentinel = external / "keep.txt"
    sentinel.write_text("preserve")
    (repo_root / "artifacts").symlink_to(external, target_is_directory=True)
    with pytest.raises(RuntimeError, match="Refusing to clean unexpected path"):
        reproduction.clean_artifacts()
    assert sentinel.read_text() == "preserve"


def test_provisional_profile_cannot_claim_a_winner(tmp_path, monkeypatch):
    verifier = load_script("verify_artifacts")
    monkeypatch.setattr(verifier, "REPO_ROOT", tmp_path)
    shutil.copytree(ROOT / "config", tmp_path / "config")
    folder = tmp_path / "artifacts/revision/uds"
    folder.mkdir(parents=True)
    source = ROOT / "artifacts/revision/uds/profile_summary.csv"
    with source.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames
        rows = list(reader)
    rows[0]["Winner"] = "invented-winner"
    rows[0]["Status"] = "pending_final_int8_cohort"
    with (folder / "profile_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(verifier.VerificationError, match="provisional profile"):
        verifier.validate_profiles()

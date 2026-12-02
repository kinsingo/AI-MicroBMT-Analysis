import csv
import json
import shutil
from pathlib import Path

import pytest
from microbmt_analysis.validation import ValidationError, scan_public_tree, validate_data_manifest

ROOT = Path(__file__).resolve().parents[1]


def test_active_measurement_manifest_and_fixed_n_extraction() -> None:
    result = validate_data_manifest(ROOT)
    with (ROOT / "data/manifest.csv").open(newline="", encoding="utf-8-sig") as handle:
        entries = list(csv.DictReader(handle))
    assert result["measurement_files"] == len(entries)
    assert result["measurement_rows"] == sum(int(row["row_count"]) for row in entries)
    assert result["fixed_n"] == {"classification": 72, "detection": 60}
    assert result["measurement_files"] == 36 and result["measurement_rows"] == 1591
    assert all("classification/resolution/" not in row["public_path"] for row in entries)


def test_unmanifested_measurement_cannot_be_silently_ignored(tmp_path):
    shutil.copytree(ROOT / "data", tmp_path / "data")
    (tmp_path / "data/classification/base/unmanifested.csv").write_text("x\n1\n")
    with pytest.raises(ValidationError, match="coverage mismatch"):
        validate_data_manifest(tmp_path)


def test_public_tree_has_no_private_identifiers_or_absolute_user_paths() -> None:
    assert scan_public_tree(ROOT)["findings"] == []


@pytest.mark.parametrize("filename,content,kind", [
    ("id_ed25519", "", "private_connection_file"),
    ("notes.md", "password" + "=example_value", "password_assignment"),
    ("notes.md", "-----BEGIN " + "OPENSSH PRIVATE KEY-----", "private_key"),
    ("notes.md", "ssh://" + "192.168.1.20", "private_connection_address"),
    ("source.py", "# lab-user" + "@edge-device:~/work$ command", "private_shell_prompt"),
])
def test_private_connection_material_is_reported_without_echoing_content(tmp_path, filename, content, kind):
    (tmp_path / filename).write_text(content)
    with pytest.raises(ValidationError, match=kind) as raised:
        scan_public_tree(tmp_path)
    if content:
        assert content not in str(raised.value)

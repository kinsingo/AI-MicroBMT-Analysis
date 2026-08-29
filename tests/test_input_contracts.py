from pathlib import Path

from microbmt_analysis.validation import scan_public_tree, validate_data_manifest


ROOT = Path(__file__).resolve().parents[1]


def test_public_measurement_manifest_is_complete() -> None:
    result = validate_data_manifest(ROOT)
    assert result["measurement_files"] == 38
    assert result["measurement_rows"] == 2608
    assert result["hardware_rows"] == 7


def test_public_tree_has_no_private_identifiers_or_absolute_user_paths() -> None:
    result = scan_public_tree(ROOT)
    assert result["findings"] == []

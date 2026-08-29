import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_all_manuscript_artifacts_exist() -> None:
    expected = json.loads((ROOT / "expected/manuscript_values.json").read_text())
    for figure in expected["figures"]:
        assert (ROOT / figure["artifact"]).is_file()
    for table in expected["tables"]:
        csv_path = ROOT / table["artifact"]
        assert csv_path.is_file()
        assert csv_path.with_suffix(".tex").is_file()


def test_exact_golden_figure_hashes() -> None:
    expected = json.loads((ROOT / "expected/manuscript_values.json").read_text())
    exact = [figure for figure in expected["figures"] if figure["validation"]["mode"] == "exact_sha256"]
    assert len(exact) == 2
    for figure in exact:
        assert digest(ROOT / figure["artifact"]) == figure["validation"]["enforced_sha256"]


def test_run_manifest_contains_no_external_artifact_path() -> None:
    manifest = json.loads((ROOT / "artifacts/audits/run_manifest.json").read_text())
    assert manifest["artifact_count"] > 20
    assert all(not Path(row["path"]).is_absolute() for row in manifest["artifacts"])


def test_uds_latex_weight_headers_keep_math_subscripts() -> None:
    content = (ROOT / "artifacts/tables/uds_winner_summary.tex").read_text()
    assert "$w_1$--$w_6$" in content
    assert "$w_1$--$w_8$" in content
    assert "$w\\_1$" not in content

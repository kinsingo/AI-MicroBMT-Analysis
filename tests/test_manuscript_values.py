import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_released_campaign_verifier_checks_the_curated_inputs_and_rankings() -> None:
    result = subprocess.run([sys.executable, "scripts/verify_artifacts.py"], cwd=ROOT, text=True, capture_output=True, check=False)
    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    assert "verification: PASS" in result.stdout
    report = json.loads((ROOT / "artifacts/revision/audits/verification_results.json").read_text())
    assert report["scope"] == "curated_campaign_reproduction"
    assert report["measurement_rows"] == 1591

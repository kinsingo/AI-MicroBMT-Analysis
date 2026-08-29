import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_full_manuscript_verifier_passes() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/verify_artifacts.py"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    assert "verification: PASS" in result.stdout

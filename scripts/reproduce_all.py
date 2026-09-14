#!/usr/bin/env python3
"""Run the complete logged-result analysis from public inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
import tempfile
import time
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
sys.path.insert(0, str(SRC))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def clean_artifacts() -> None:
    target = (REPO_ROOT / "artifacts").resolve()
    if target.parent != REPO_ROOT.resolve() or target.name != "artifacts":
        raise RuntimeError(f"Refusing to clean unexpected path: {target}")
    target.mkdir(parents=True, exist_ok=True)
    allowed = {"figures", "tables", "audits", "derived"}
    for name in allowed:
        child = target / name
        if child.exists():
            shutil.rmtree(child)
        child.mkdir(parents=True)


def invalidate_run_reports() -> None:
    """Remove provenance and validation claims from a previous run."""

    for name in (
        "input_validation.json",
        "run_manifest.json",
        "verification_results.json",
        "verification_report.md",
    ):
        (REPO_ROOT / "artifacts" / "audits" / name).unlink(missing_ok=True)


def copy_audit_sources() -> list[Path]:
    """Expose key plot-data sources under the stable audit filenames."""

    aliases = {
        "artifacts/derived/concurrency/classification_fixed_n_224_plot_data.csv":
            "artifacts/audits/classification_fixed_n_224_plot_data.csv",
        "artifacts/derived/concurrency/classification_s6_workload.csv":
            "artifacts/audits/classification_s6_workload.csv",
        "artifacts/derived/detection_radar/single_stream_throughput_data.csv":
            "artifacts/audits/detection_single_stream_throughput_data.csv",
        "artifacts/derived/detection_radar/offline_throughput_data.csv":
            "artifacts/audits/detection_offline_throughput_data.csv",
    }
    outputs: list[Path] = []
    for source_name, destination_name in aliases.items():
        source = REPO_ROOT / source_name
        destination = REPO_ROOT / destination_name
        if not source.is_file():
            raise RuntimeError(f"Missing audit source: {source}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        outputs.append(destination)
    return outputs


def write_run_manifest(started: float) -> Path:
    import matplotlib
    import numpy
    import pandas
    import seaborn

    artifacts = []
    for path in sorted((REPO_ROOT / "artifacts").rglob("*")):
        if not path.is_file() or path.name == "run_manifest.json":
            continue
        artifacts.append(
            {
                "path": str(path.relative_to(REPO_ROOT)),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    payload = {
        "status": "generated; run verify_artifacts.py for manuscript validation",
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": numpy.__version__,
            "pandas": pandas.__version__,
            "matplotlib": matplotlib.__version__,
            "seaborn": seaborn.__version__,
        },
        "artifact_count": len(artifacts),
        "artifacts": artifacts,
    }
    output = REPO_ROOT / "artifacts" / "audits" / "run_manifest.json"
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return output


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Reproduce all data-derived Figure/Table artifacts in the AI-MicroBMT JPDC manuscript."
    )
    parser.add_argument("--clean", action="store_true", help="Remove and regenerate only this repository's artifacts/ tree.")
    args = parser.parse_args()
    started = time.monotonic()
    os.chdir(REPO_ROOT)
    if args.clean:
        clean_artifacts()
    else:
        for name in ("figures", "tables", "audits", "derived"):
            (REPO_ROOT / "artifacts" / name).mkdir(parents=True, exist_ok=True)
    invalidate_run_reports()

    with tempfile.TemporaryDirectory(prefix="microbmt-matplotlib-") as mpl_config:
        os.environ["MPLCONFIGDIR"] = mpl_config

        from microbmt_analysis import base_scores, classification, concurrency, detection_radar, fixed_n_figure, tables, uds
        from microbmt_analysis.validation import validate_inputs

        print("[1/9] Validating public inputs and release boundary")
        validate_inputs(REPO_ROOT)
        print("[2/9] Reproducing activation, resolution, feasibility, and scenario analyses")
        classification.run(REPO_ROOT)
        print("[3/9] Computing base-suite and resolution component intermediates")
        base_scores.main()
        print("[4/9] Computing classification/detection fixed-N S6 and detection components")
        concurrency.main()
        print("[5/9] Rendering the classification fixed-N publication Figure")
        fixed_n_figure.main()
        print("[6/9] Computing final S1--S8 matrices and profile-specific UDSs")
        uds.main()
        print("[7/9] Rendering the object-detection throughput radar")
        detection_radar.run(REPO_ROOT)
        print("[8/9] Rendering manuscript-facing CSV and LaTeX tables")
        tables.run(REPO_ROOT)
        copy_audit_sources()
        print("[9/9] Writing artifact provenance manifest")
        manifest = write_run_manifest(started)

    print(f"Reproduction completed in {time.monotonic() - started:.1f}s")
    print(f"Run manifest: {manifest.relative_to(REPO_ROOT)}")
    print("Next: python scripts/verify_artifacts.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

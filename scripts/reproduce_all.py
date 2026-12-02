#!/usr/bin/env python3
"""Reproduce all manuscript analyses from the packaged INT8 campaign."""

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


def artifact_root() -> Path:
    return REPO_ROOT / "artifacts" / "revision"


def clean_artifacts() -> None:
    """Clean only disposable revision outputs; historical results are retained."""
    target = artifact_root().resolve()
    expected = REPO_ROOT.resolve() / "artifacts" / "revision"
    if target != expected:
        raise RuntimeError(f"Refusing to clean unexpected path: {target}")
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)


def invalidate_run_reports() -> None:
    """Remove provenance and validation claims from a previous run."""

    for name in (
        "input_validation.json",
        "run_manifest.json",
        "verification_results.json",
        "verification_report.md",
    ):
        (artifact_root() / "audits" / name).unlink(missing_ok=True)


def copy_audit_sources() -> list[Path]:
    """Expose key plot-data sources under the stable audit filenames."""

    aliases = {
        "concurrency/classification_fixed_n_224_plot_data.csv":
            "audits/classification_fixed_n_224_plot_data.csv",
        "concurrency/classification_s5_workload.csv":
            "audits/classification_s5_workload.csv",
        "detection_radar/single_stream_throughput_data.csv":
            "audits/detection_single_stream_throughput_data.csv",
        "detection_radar/offline_throughput_data.csv":
            "audits/detection_offline_throughput_data.csv",
    }
    outputs: list[Path] = []
    for source_name, destination_name in aliases.items():
        source = artifact_root() / source_name
        destination = artifact_root() / destination_name
        if not source.is_file():
            raise RuntimeError(f"Missing audit source: {source}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        outputs.append(destination)
    return outputs


def write_run_manifest(started: float, *, retained_publication_figures: bool = False) -> Path:
    import matplotlib
    import numpy
    import pandas
    import seaborn

    artifacts = []
    for path in sorted(artifact_root().rglob("*")):
        if not path.is_file() or path.name == "run_manifest.json":
            continue
        artifacts.append(
            {
                "path": path.relative_to(REPO_ROOT).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    payload = {
        "status": "generated_int8_campaign",
        "component_ids": ["S1", "S2", "S3", "S4", "S5", "S6"],
        "inputs": {
            relative: sha256(REPO_ROOT / relative)
            for relative in ("data/manifest.csv", "data/metadata/hardware.csv", "config/paper.json")
        },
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
        "figure_provenance": "retained_publication_files" if retained_publication_figures else "rendered_in_this_run",
    }
    output = artifact_root() / "audits" / "run_manifest.json"
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return output


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Reproduce all data-derived Figure/Table artifacts in the AI-MicroBMT JSA manuscript."
    )
    parser.add_argument("--clean", action="store_true", help="Regenerate artifacts/revision only; historical results remain untouched.")
    args = parser.parse_args()
    started = time.monotonic()
    os.chdir(REPO_ROOT)
    if args.clean:
        clean_artifacts()
    else:
        for name in ("figures", "tables", "audits"):
            (artifact_root() / name).mkdir(parents=True, exist_ok=True)
    invalidate_run_reports()

    with tempfile.TemporaryDirectory(prefix="microbmt-matplotlib-") as mpl_config:
        os.environ["MPLCONFIGDIR"] = mpl_config

        from microbmt_analysis import base_scores, classification, concurrency, detection_radar, fixed_n_figure, tables, uds
        from microbmt_analysis.validation import validate_inputs

        print("[1/9] Validating public inputs and release boundary")
        validate_inputs(REPO_ROOT)
        print("[2/9] Reproducing activation, feasibility, and scenario analyses")
        classification.run(REPO_ROOT)
        print("[3/9] Computing base-suite component intermediates")
        base_scores.main()
        print("[4/9] Computing fixed-N diagnostics and detection components")
        concurrency.main()
        print("[5/9] Rendering the classification fixed-N publication Figure")
        fixed_n_figure.main()
        print("[6/9] Computing common/conditional S1--S6 revision matrices")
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

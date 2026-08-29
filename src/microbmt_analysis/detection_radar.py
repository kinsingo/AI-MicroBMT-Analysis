"""Reproduce the manuscript's object-detection throughput radar Figure.

Missing deployments remain missing in the exported numeric data.  They are
mapped to the radial origin only while rendering, as declared by the Figure
caption; Single-Stream measurements are never substituted for missing Offline
measurements.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import struct
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


FAMILIES = ("yolov5", "yolov7", "yolov8", "yolov9", "yolov10", "yolo11", "yolo12")
DEVICES = (
    "Apple M4 CPU",
    "Apple M4 ANE",
    "Mobilint-ARIES",
    "DeepX M1",
    "Hailo-8",
    "RTX PRO 6000 Max-Q",
)
COLORS = {
    "Apple M4 CPU": "#9467bd",
    "Apple M4 ANE": "#d62728",
    "Mobilint-ARIES": "#2ca02c",
    "DeepX M1": "#ff7f0e",
    "Hailo-8": "#1f77b4",
    "RTX PRO 6000 Max-Q": "#e377c2",
}
MODEL_SUFFIXES = (
    "_opset12_bgr2rgb_normalized_quantized_model_compiled",
    "_bgr2rgb_normalized_quantized_model_compiled",
    "_trained_opset13",
    "_pretrained_opset13",
    "_pretrained_opset14",
    "_dynamic_batch_opset12",
    "_dynamic_batch",
    "_opset12",
    "_opset13",
    "_opset14",
)


class DetectionRadarError(RuntimeError):
    """Raised when an input cannot be interpreted without guessing."""


def normalize_model(value: str) -> str:
    result = value.strip()
    changed = True
    while changed:
        changed = False
        for suffix in MODEL_SUFFIXES:
            if result.endswith(suffix):
                result = result[: -len(suffix)]
                changed = True
                break
    return result


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def png_dimensions(path: Path) -> tuple[int, int]:
    header = path.read_bytes()[:24]
    if header[:8] != b"\x89PNG\r\n\x1a\n":
        raise DetectionRadarError(f"Not a PNG: {path}")
    return struct.unpack(">II", header[16:24])


def _read_inputs(data_dir: Path, scenario: str) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    frames: list[pd.DataFrame] = []
    sources: list[dict[str, object]] = []
    suffix = "single_stream" if scenario == "Single-Stream" else "offline"
    expected_columns = (
        ["task", "scenario", "mAP50", "sample_latency_average", "accelerator_type", "benchmark_model"]
        if scenario == "Single-Stream"
        else ["task", "scenario", "mAP50", "samples_per_second", "accelerator_type", "benchmark_model"]
    )
    for family in FAMILIES:
        path = data_dir / f"{family}_{suffix}.csv"
        if not path.is_file():
            raise DetectionRadarError(f"Missing input: {path}")
        frame = pd.read_csv(path)
        if list(frame.columns) != expected_columns:
            raise DetectionRadarError(
                f"{path.name}: expected columns {expected_columns}, got {list(frame.columns)}"
            )
        if not frame["task"].eq("Object Detection").all() or not frame["scenario"].eq(scenario).all():
            raise DetectionRadarError(f"{path.name}: unexpected task or scenario")
        frame = frame.copy()
        frame["normalized_model"] = frame["benchmark_model"].map(normalize_model)
        frames.append(frame)
        sources.append(
            {
                "path": str(path.relative_to(data_dir.parents[2])),
                "rows": len(frame),
                "sha256": sha256(path),
            }
        )
    combined = pd.concat(frames, ignore_index=True)
    selected = combined[combined["accelerator_type"].isin(DEVICES)].copy()
    if selected.duplicated(["accelerator_type", "normalized_model"]).any():
        duplicate = selected.loc[
            selected.duplicated(["accelerator_type", "normalized_model"], keep=False),
            ["accelerator_type", "normalized_model"],
        ]
        raise DetectionRadarError(f"Duplicate normalized keys:\n{duplicate.head()}")
    return selected, sources


def _build_long_data(single: pd.DataFrame, offline: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    cpu_models = set(
        single.loc[single["accelerator_type"].eq("Apple M4 CPU"), "normalized_model"]
    ) & set(offline.loc[offline["accelerator_type"].eq("Apple M4 CPU"), "normalized_model"])
    models = sorted(cpu_models)
    if len(models) != 20:
        raise DetectionRadarError(f"Expected the 20-model CPU reference set, found {len(models)}")

    single_index = single.set_index(["accelerator_type", "normalized_model"])
    offline_index = offline.set_index(["accelerator_type", "normalized_model"])
    rows: list[dict[str, object]] = []
    for scenario, indexed, value_column in (
        ("Single-Stream", single_index, "sample_latency_average"),
        ("Offline", offline_index, "samples_per_second"),
    ):
        for device in DEVICES:
            for model in models:
                key = (device, model)
                if key not in indexed.index:
                    rows.append(
                        {
                            "scenario": scenario,
                            "accelerator": device,
                            "model": model,
                            "status": "missing_deployment",
                            "throughput_original": math.nan,
                        }
                    )
                    continue
                raw = indexed.loc[key, value_column]
                value = float(raw)
                if not math.isfinite(value) or value <= 0:
                    raise DetectionRadarError(f"{scenario} {key}: non-positive/non-finite measurement")
                throughput = 1000.0 / value if scenario == "Single-Stream" else value
                rows.append(
                    {
                        "scenario": scenario,
                        "accelerator": device,
                        "model": model,
                        "status": "measured",
                        "throughput_original": throughput,
                    }
                )
    long = pd.DataFrame(rows)
    measured = long.loc[long["status"].eq("measured"), "throughput_original"]
    max_log = float(np.log10(measured + 1.0).max())
    if max_log <= 0:
        raise DetectionRadarError("Cannot scale an empty/non-positive throughput set")
    long["throughput_scaled"] = np.where(
        long["status"].eq("measured"),
        np.log10(long["throughput_original"] + 1.0) * (100.0 / max_log),
        np.nan,
    )
    long["plot_radius"] = long["throughput_scaled"].fillna(0.0)
    if len(long) != 2 * len(DEVICES) * len(models):
        raise DetectionRadarError(f"Unexpected long-data size: {len(long)}")
    return long, models


def _plot(long: pd.DataFrame, models: list[str], output: Path) -> None:
    angles = np.linspace(0, 2 * np.pi, len(models), endpoint=False).tolist()
    closed_angles = angles + angles[:1]
    figure = plt.figure(figsize=(14.4, 2423 / 300), dpi=300)
    axes = [figure.add_subplot(121, projection="polar"), figure.add_subplot(122, projection="polar")]

    for axis, scenario, title in zip(
        axes,
        ("Single-Stream", "Offline"),
        ("(a) Single-Stream Throughput", "(b) Offline Throughput"),
    ):
        subset = long[long["scenario"].eq(scenario)]
        for device in DEVICES:
            indexed = subset[subset["accelerator"].eq(device)].set_index("model")
            values = [float(indexed.loc[model, "plot_radius"]) for model in models]
            values += values[:1]
            axis.plot(closed_angles, values, "o-", linewidth=2, markersize=3, label=device, color=COLORS[device])
            axis.fill(closed_angles, values, alpha=0.15, color=COLORS[device])
        axis.set_theta_offset(np.pi / 2)
        axis.set_theta_direction(-1)
        axis.set_xticks(angles)
        axis.set_xticklabels(models, fontsize=8)
        axis.set_ylim(0, 100)
        axis.set_yticks([20, 40, 60, 80, 100])
        axis.set_yticklabels(["20", "40", "60", "80", "100"], fontsize=8)
        axis.set_title(title, fontsize=13, fontweight="bold", pad=15)

    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        ncol=3,
        fontsize=11,
        frameon=True,
    )
    figure.subplots_adjust(left=0.04, right=0.98, bottom=0.04, top=0.82, wspace=0.26)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=300, facecolor="white")
    plt.close(figure)


def run(repo_root: Path) -> list[Path]:
    data_dir = repo_root / "data" / "detection" / "base"
    figure_dir = repo_root / "artifacts" / "figures"
    derived_dir = repo_root / "artifacts" / "derived" / "detection_radar"
    audit_dir = repo_root / "artifacts" / "audits"
    figure_dir.mkdir(parents=True, exist_ok=True)
    derived_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)

    single, single_sources = _read_inputs(data_dir, "Single-Stream")
    offline, offline_sources = _read_inputs(data_dir, "Offline")
    long, models = _build_long_data(single, offline)

    long_path = derived_dir / "detection_radar_plot_data.csv"
    single_path = derived_dir / "single_stream_throughput_data.csv"
    offline_path = derived_dir / "offline_throughput_data.csv"
    figure_path = figure_dir / "combined_radar_chart_log10_single_column.png"
    audit_path = audit_dir / "detection_radar_audit.json"
    long.to_csv(long_path, index=False, float_format="%.12g")
    long[long["scenario"].eq("Single-Stream")].to_csv(single_path, index=False, float_format="%.12g")
    long[long["scenario"].eq("Offline")].to_csv(offline_path, index=False, float_format="%.12g")
    _plot(long, models, figure_path)

    width, height = png_dimensions(figure_path)
    missing = long[long["status"].eq("missing_deployment")]
    audit = {
        "figure": str(figure_path.relative_to(repo_root)),
        "figure_sha256": sha256(figure_path),
        "dimensions_px": [width, height],
        "models": models,
        "devices": list(DEVICES),
        "scaling": "100 * log10(throughput + 1) / global_max_log10",
        "missing_measurements": missing[["scenario", "accelerator", "model"]].to_dict("records"),
        "missing_policy": "NA in numeric data; radial origin only in the visualization",
        "offline_fallback_used": False,
        "input_sources": single_sources + offline_sources,
    }
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return [figure_path, long_path, single_path, offline_path, audit_path]


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[2])

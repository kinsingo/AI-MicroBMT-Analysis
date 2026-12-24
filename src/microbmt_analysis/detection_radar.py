"""Reproduce the manuscript's object-detection throughput radar Figure.

Missing deployments remain missing in the exported numeric data.  They appear as gaps in the plotted curves; Single-Stream measurements are never substituted for missing Offline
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
from .config import BASELINE_DEVICE, ACCELERATOR_COLORS as COLORS, PAPER_CONFIG

DEVICES = tuple(PAPER_CONFIG["detection"]["cohort_devices"])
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
                "path": path.relative_to(data_dir.parents[2]).as_posix(),
                "rows": len(frame),
                "sha256": sha256(path),
            }
        )
    combined = pd.concat(frames, ignore_index=True)
    selected = combined[combined["accelerator_type"].isin((*DEVICES, BASELINE_DEVICE))].copy()
    if selected.duplicated(["accelerator_type", "normalized_model"]).any():
        duplicate = selected.loc[
            selected.duplicated(["accelerator_type", "normalized_model"], keep=False),
            ["accelerator_type", "normalized_model"],
        ]
        raise DetectionRadarError(f"Duplicate normalized keys:\n{duplicate.head()}")
    return selected, sources


def _build_long_data(single: pd.DataFrame, offline: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    cpu_models = set(
        single.loc[single["accelerator_type"].eq(BASELINE_DEVICE), "normalized_model"]
    ) & set(offline.loc[offline["accelerator_type"].eq(BASELINE_DEVICE), "normalized_model"])
    def model_order(model):
        family = next(name for name in FAMILIES if model.startswith(name))
        size = model[len(family):].rstrip("u")
        return FAMILIES.index(family), ("", "t", "n", "s", "m", "x").index(size)

    models = sorted(cpu_models, key=model_order)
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
    long["plot_radius"] = long["throughput_scaled"]
    if len(long) != 2 * len(DEVICES) * len(models):
        raise DetectionRadarError(f"Unexpected long-data size: {len(long)}")
    return long, models


def _plot(long: pd.DataFrame, models: list[str], output: Path) -> None:
    angles = np.linspace(0, 2 * np.pi, len(models), endpoint=False).tolist()
    closed_angles = angles + angles[:1]
    figure, axes = plt.subplots(2, 1, subplot_kw={"projection": "polar"}, figsize=(3.8, 5.9))
    max_log = np.log10(1 + long["throughput_original"].max())
    ticks = [value for value in (1, 3, 10, 30, 100, 300, 1000) if np.log10(1 + value) < max_log]
    for axis, scenario in zip(axes, ("Single-Stream", "Offline")):
        subset = long[long["scenario"].eq(scenario)]
        for device in DEVICES:
            indexed = subset[subset["accelerator"].eq(device)].set_index("model")
            values = indexed.loc[models, "plot_radius"].to_list()
            axis.plot(closed_angles, values + values[:1], marker="o", linewidth=1,
                      markersize=1.8, label=device, color=COLORS[device])
        axis.set_theta_offset(np.pi / 2)
        axis.set_theta_direction(-1)
        axis.set_xticks(angles, labels=[])
        for angle, model in zip(angles, models):
            rotation = 90 - np.degrees(angle)
            flip = np.cos(np.radians(rotation)) < -1e-8
            axis.text(angle, 104, model, fontsize=6.8, rotation=rotation + (180 if flip else 0),
                      rotation_mode="anchor", va="center", ha="right" if flip else "left")
        axis.set_ylim(0, 100)
        axis.set_yticks([100 * np.log10(1 + value) / max_log for value in ticks],
                        labels=[str(value) for value in ticks], fontsize=6.5)
        axis.grid(linewidth=.45, alpha=.7)
    figure.text(.035, .93, "(a) Single-Stream", fontsize=9, va="top")
    figure.text(.035, .44, "(b) Offline", fontsize=9, va="top")
    figure.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3,
                  frameon=False, fontsize=7.8, columnspacing=1)
    figure.subplots_adjust(left=.14, right=.86, bottom=.080, top=.855, hspace=.66)
    figure.savefig(output, dpi=400, facecolor="white")
    plt.close(figure)


def run(repo_root: Path, artifact_root: Path | None = None) -> list[Path]:
    data_dir = repo_root / "data" / "detection" / "base"
    artifact_root = artifact_root or repo_root / "artifacts" / "revision"
    figure_dir = artifact_root / "figures"
    derived_dir = artifact_root / "detection_radar"
    audit_dir = artifact_root / "audits"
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
        "figure": figure_path.relative_to(repo_root).as_posix(),
        "figure_sha256": sha256(figure_path),
        "dimensions_px": [width, height],
        "models": models,
        "devices": list(DEVICES),
        "scaling": "100 * log10(throughput + 1) / global_max_log10",
        "missing_measurements": missing[["scenario", "accelerator", "model"]].to_dict("records"),
        "missing_policy": "NA in numeric data; gap in the plotted curve",
        "offline_fallback_used": False,
        "input_sources": single_sources + offline_sources,
    }
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return [figure_path, long_path, single_path, offline_path, audit_path]


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[2])

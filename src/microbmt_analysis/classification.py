"""Reproduce the classification analyses used by the AI-MicroBMT paper.

The module deliberately separates numerical calculation from rendering.  All
inputs are immutable, compact benchmark exports below ``data/classification``;
all outputs are written below ``artifacts``.  No result from another checkout
or from the manuscript directory is consumed.

Public entry point
------------------
``run(repo_root)`` reproduces the two activation-sweep figures, the
resolution-scaling figure, the 67-workload feasibility table, the strict
common-set scenario table, and their numerical/provenance audits.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D

from .config import (
    ACCELERATOR_COLORS,
    ACCELERATOR_DISPLAY_NAMES,
    ACCELERATOR_MARKERS,
    ACTIVATION_NAMES,
    ALL_ACCELERATORS,
    BASELINE_DEVICE,
    BASELINE_RESOLUTION,
    CASE_ANALYSIS_NPUS,
    CASE_MIN_ABSOLUTE_ACCURACY,
    CASE_TAU_ACCURACY_DROP_PCT,
    CASE_TOTAL_MODELS,
    MODEL_NAME_STRIP_SUFFIXES,
    NPU_ACCELERATORS,
    RESOLUTION_MODEL_FAMILIES,
)


class DataValidationError(RuntimeError):
    """Raised when a public input cannot support an unambiguous analysis."""


BASE_FAMILIES = (
    "convnext",
    "densenet",
    "mobilenet",
    "mobilenet_activation",
    "regnet",
    "resnet",
    "resnet_activation",
    "resnext50",
    "shufflenet",
    "vit",
)

ACTIVATION_FAMILIES = {
    "mobilenet_activation": "MobileNetV2",
    "resnet_activation": "ResNet18",
}
ACTIVATION_ORDER = tuple(name.upper() for name in ACTIVATION_NAMES)

# This palette reproduces the publication activation figures.  It is kept
# local because those figures predate the colorblind palette used by the
# resolution and fixed-N figures.
ACTIVATION_COLORS = {
    "Apple M4 ANE": "#d62728",
    "Mobilint-ARIES": "#2ca02c",
    "DeepX M1": "#ff7f0e",
    "Hailo-8": "#1f77b4",
    "Qualcomm QCS6490": "#8c564b",
    "RTX PRO 6000 Max-Q": "#e377c2",
}

EXPECTED_CASE_COUNTS = {
    "DeepX M1": (48, 5, 3, 11),
    "Mobilint-ARIES": (63, 0, 4, 0),
    "Hailo-8": (48, 1, 6, 12),
    "Qualcomm QCS6490": (44, 9, 12, 2),
    "Apple M4 ANE": (54, 13, 0, 0),
    "RTX PRO 6000 Max-Q": (67, 0, 0, 0),
}

SCENARIO_DEVICE_ORDER = (
    "Apple M4 ANE",
    "RTX PRO 6000 Max-Q",
    "Mobilint-ARIES",
    "DeepX M1",
    "Hailo-8",
    "Qualcomm QCS6490",
)
EXPECTED_SCENARIO_DISPLAY = {
    "Apple M4 ANE": (21.9, 7.3),
    "RTX PRO 6000 Max-Q": (12.7, 23.2),
    "Mobilint-ARIES": (11.0, 18.0),
    "DeepX M1": (6.1, 7.4),
    "Hailo-8": (4.4, 7.5),
    "Qualcomm QCS6490": (4.2, 2.0),
}

MODEL_RAW_TO_LABEL = {
    "mobilenetv2_w1_0": "MobileNetV2",
    "resnet50_w1_0": "ResNet-50",
    "resnet101_w1_0": "ResNet-101",
}
MODEL_ORDER = tuple(RESOLUTION_MODEL_FAMILIES)
MODEL_RAW_ORDER = tuple(
    next(raw for raw, label in MODEL_RAW_TO_LABEL.items() if label == model)
    for model in MODEL_ORDER
)
RESOLUTION_ORDER = tuple(range(48, 449, 16))
RESOLUTION_JOIN_KEY = ["accelerator_type", "benchmark_model", "resolution"]

SINGLE_COLUMNS = [
    "task",
    "scenario",
    "accuracy",
    "sample_latency_average",
    "accelerator_type",
    "benchmark_model",
]
OFFLINE_COLUMNS = [
    "task",
    "scenario",
    "accuracy",
    "samples_per_second",
    "accelerator_type",
    "benchmark_model",
]
RESOLUTION_SINGLE_COLUMNS = [
    "task",
    "scenario",
    "accuracy",
    "sample_latency_average",
    "accelerator_type",
    "input_resolution",
    "benchmark_model",
]
RESOLUTION_OFFLINE_COLUMNS = [
    "task",
    "scenario",
    "accuracy",
    "samples_per_second",
    "accelerator_type",
    "input_resolution",
    "benchmark_model",
]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise DataValidationError(message)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _relative(path: Path, repo_root: Path) -> str:
    return path.resolve().relative_to(repo_root.resolve()).as_posix()


def _write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return path


def _write_frame(
    frame: pd.DataFrame,
    path: Path,
    *,
    float_format: str | None = "%.12g",
) -> Path:
    frame.to_csv(path, index=False, float_format=float_format, lineterminator="\n")
    return path


def _normalize_model(value: str) -> str:
    result = str(value).strip()
    for suffix in MODEL_NAME_STRIP_SUFFIXES:
        result = result.replace(suffix, "")
    return result


def _read_csv_exact(path: Path, columns: list[str]) -> pd.DataFrame:
    _require(path.is_file(), f"Missing input: {path}")
    frame = pd.read_csv(path, encoding="utf-8-sig")
    _require(
        list(frame.columns) == columns,
        f"{path.name}: schema mismatch; expected {columns}, got {list(frame.columns)}",
    )
    return frame


def _load_base_scenario(repo_root: Path, scenario: str) -> pd.DataFrame:
    """Load the ten classification families for one execution scenario."""

    base_dir = repo_root / "data" / "classification" / "base"
    if scenario == "Single-Stream":
        suffix = "single_stream"
        columns = SINGLE_COLUMNS
        metric = "sample_latency_average"
    elif scenario == "Offline":
        suffix = "offline"
        columns = OFFLINE_COLUMNS
        metric = "samples_per_second"
    else:
        raise ValueError(f"Unsupported scenario: {scenario}")

    frames: list[pd.DataFrame] = []
    input_paths: list[Path] = []
    for family in BASE_FAMILIES:
        path = base_dir / f"{family}_{suffix}.csv"
        frame = _read_csv_exact(path, columns)
        _require(
            frame["task"].eq("Image Classification").all(),
            f"{path.name}: mixed task values",
        )
        _require(
            frame["scenario"].eq(scenario).all(),
            f"{path.name}: mixed scenario values",
        )
        frame = frame.copy()
        frame["family"] = family
        frame["source_file"] = _relative(path, repo_root)
        frame["source_line"] = np.arange(len(frame), dtype=int) + 2
        frames.append(frame)
        input_paths.append(path)

    observed = {
        path.name.removesuffix(f"_{suffix}.csv")
        for path in base_dir.glob(f"*_{suffix}.csv")
    }
    _require(
        observed == set(BASE_FAMILIES),
        f"Unexpected {scenario} family set: {sorted(observed)}",
    )

    result = pd.concat(frames, ignore_index=True)
    result["normalized_model"] = result["benchmark_model"].map(_normalize_model)
    result["accuracy"] = pd.to_numeric(result["accuracy"], errors="coerce")
    result[metric] = pd.to_numeric(result[metric], errors="coerce")
    _require(result["accuracy"].notna().all(), f"{scenario}: non-numeric accuracy")
    _require(result[metric].notna().all(), f"{scenario}: non-numeric {metric}")
    _require(
        np.isfinite(result[["accuracy", metric]].to_numpy(dtype=float)).all(),
        f"{scenario}: non-finite numeric input",
    )
    _require(result["accuracy"].between(0, 100).all(), f"{scenario}: accuracy outside [0,100]")
    _require((result[metric] > 0).all(), f"{scenario}: non-positive {metric}")
    _require(
        not result.duplicated(["accelerator_type", "normalized_model"]).any(),
        f"{scenario}: duplicate normalized device/model key",
    )
    _require(
        set(result["accelerator_type"]) == set(ALL_ACCELERATORS),
        f"{scenario}: device-set mismatch",
    )
    result.attrs["input_paths"] = input_paths
    return result


def _extract_activation(value: str) -> str:
    normalized = str(value).lower()
    for activation in ACTIVATION_NAMES:
        if f"_{activation.lower()}_" in normalized:
            return activation.upper()
    raise DataValidationError(f"Cannot extract activation from model name: {value!r}")


def compute_activation_analysis(
    single_stream: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return plot-ready speedup and relative-quality-drop observations."""

    selected = single_stream[single_stream["family"].isin(ACTIVATION_FAMILIES)].copy()
    selected["Activation"] = selected["benchmark_model"].map(_extract_activation)
    selected["Model"] = selected["family"].map(ACTIVATION_FAMILIES)
    _require(selected["Model"].notna().all(), "Activation family mapping failed")

    baselines = selected[selected["accelerator_type"] == BASELINE_DEVICE][
        ["Model", "Activation", "accuracy", "sample_latency_average"]
    ].copy()
    _require(
        not baselines.duplicated(["Model", "Activation"]).any(),
        "Duplicate activation CPU baseline",
    )
    for model in ACTIVATION_FAMILIES.values():
        observed = set(baselines.loc[baselines["Model"] == model, "Activation"])
        _require(
            observed == set(ACTIVATION_ORDER),
            f"{model}: expected ten CPU activation baselines, got {sorted(observed)}",
        )

    baselines = baselines.rename(
        columns={
            "accuracy": "BaselineAccuracy",
            "sample_latency_average": "BaselineLatencyMs",
        }
    )
    npu = selected[selected["accelerator_type"] != BASELINE_DEVICE].merge(
        baselines, on=["Model", "Activation"], how="left", validate="many_to_one"
    )
    _require(
        npu[["BaselineAccuracy", "BaselineLatencyMs"]].notna().all().all(),
        "Activation observation lacks its CPU baseline",
    )

    npu["Speedup"] = npu["BaselineLatencyMs"] / npu["sample_latency_average"]
    npu["RelativeAccuracyDropPct"] = (
        100.0 * (npu["BaselineAccuracy"] - npu["accuracy"]) / npu["BaselineAccuracy"]
    )
    _require(
        (npu["Speedup"] > 0).all() and np.isfinite(npu["Speedup"]).all(),
        "Activation analysis produced an invalid speedup",
    )

    speedup = (
        npu.groupby(["Model", "Activation", "accelerator_type"], as_index=False)[
            "Speedup"
        ]
        .mean()
        .rename(columns={"accelerator_type": "Accelerator"})
    )
    quality = (
        npu.groupby(["Model", "Activation", "accelerator_type"], as_index=False)
        .agg(
            BaselineAccuracy=("BaselineAccuracy", "mean"),
            DeviceAccuracy=("accuracy", "mean"),
            RelativeAccuracyDropPct=("RelativeAccuracyDropPct", "mean"),
        )
        .rename(columns={"accelerator_type": "Accelerator"})
    )

    model_order = {"MobileNetV2": 0, "ResNet18": 1}
    activation_order = {name: index for index, name in enumerate(ACTIVATION_ORDER)}
    accelerator_order = {name: index for index, name in enumerate(NPU_ACCELERATORS)}
    for frame in (speedup, quality):
        frame["_model_order"] = frame["Model"].map(model_order)
        frame["_activation_order"] = frame["Activation"].map(activation_order)
        frame["_accelerator_order"] = frame["Accelerator"].map(accelerator_order)
        frame.sort_values(
            ["_model_order", "_activation_order", "_accelerator_order"], inplace=True
        )
        frame.drop(
            columns=["_model_order", "_activation_order", "_accelerator_order"],
            inplace=True,
        )
        frame.reset_index(drop=True, inplace=True)
    return speedup, quality


def _build_activation_legacy_audits(
    speedup: pd.DataFrame,
    quality: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Build stable plot-data aliases used by the manuscript validator.

    The publication-era activation script wrote two wide speedup matrices and
    three degradation CSVs.  Keeping those schemas here makes the public
    artifact repository directly comparable with the frozen analysis output,
    while the normalized long-form frames remain the renderer inputs.
    """

    speedup_frames: dict[str, pd.DataFrame] = {}
    for model, suffix in (
        ("MobileNetV2", "mobilenetv2"),
        ("ResNet18", "resnet18"),
    ):
        wide = speedup.loc[speedup["Model"] == model].pivot_table(
            index="Activation",
            columns="Accelerator",
            values="Speedup",
            aggfunc="mean",
        )
        wide.index.name = "activation"
        wide.columns.name = None
        speedup_frames[f"activation_speedup_{suffix}.csv"] = wide.reset_index()

    detailed = quality.rename(
        columns={
            "Accelerator": "Hardware",
            "BaselineAccuracy": "Baseline_Accuracy",
            "DeviceAccuracy": "NPU_Accuracy",
            "RelativeAccuracyDropPct": "Degradation_Percentage",
        }
    ).copy()
    detailed["Accuracy_Degradation"] = (
        detailed["Baseline_Accuracy"] - detailed["NPU_Accuracy"]
    )
    # Preserve the operation order of the frozen generator.  Multiplying
    # after division is numerically equivalent to the normalized renderer
    # metric, but also reproduces its full-precision CSV byte for byte.
    detailed["Degradation_Percentage"] = (
        detailed["Accuracy_Degradation"] / detailed["Baseline_Accuracy"] * 100.0
    )
    detailed = detailed[
        [
            "Model",
            "Hardware",
            "Activation",
            "Baseline_Accuracy",
            "NPU_Accuracy",
            "Accuracy_Degradation",
            "Degradation_Percentage",
        ]
    ]

    # Match the row traversal of the publication-era generator: each model's
    # source CSV listed SILU through ELU, and target order followed config.py.
    model_order = {"MobileNetV2": 0, "ResNet18": 1}
    activation_order = {
        activation: index for index, activation in enumerate(reversed(ACTIVATION_ORDER))
    }
    accelerator_order = {
        accelerator: index for index, accelerator in enumerate(NPU_ACCELERATORS)
    }
    detailed = (
        detailed.assign(
            _model_order=detailed["Model"].map(model_order),
            _activation_order=detailed["Activation"].map(activation_order),
            _accelerator_order=detailed["Hardware"].map(accelerator_order),
        )
        .sort_values(
            ["_model_order", "_activation_order", "_accelerator_order"],
            kind="stable",
        )
        .drop(columns=["_model_order", "_activation_order", "_accelerator_order"])
        .reset_index(drop=True)
    )

    activation_summary = (
        detailed.groupby("Activation")
        .agg(
            {
                "Degradation_Percentage": ["mean", "std", "min", "max"],
                "NPU_Accuracy": ["mean", "min"],
                "Baseline_Accuracy": "mean",
            }
        )
        .round(2)
    )
    activation_summary.columns = [
        "_".join(column).strip() for column in activation_summary.columns.to_flat_index()
    ]
    activation_summary = activation_summary.reset_index()

    platform_summary = (
        detailed.groupby("Hardware")
        .agg(
            {
                "Degradation_Percentage": ["mean", "std", "max"],
                "NPU_Accuracy": ["mean", "std", "min"],
            }
        )
        .round(2)
    )
    platform_summary.columns = [
        "_".join(column).strip() for column in platform_summary.columns.to_flat_index()
    ]
    platform_summary = platform_summary.reset_index()

    return {
        **speedup_frames,
        "detailed_degradation_data.csv": detailed,
        "activation_degradation_summary.csv": activation_summary,
        "npu_platform_summary.csv": platform_summary,
    }


def _activation_publication_style() -> dict[str, Any]:
    return {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.labelsize": 12,
        "xtick.labelsize": 9.33,
        "ytick.labelsize": 9.33,
        "legend.fontsize": 8.67,
        "legend.title_fontsize": 10,
        "axes.linewidth": 0.53,
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
    }


def _render_activation_speedup(data: pd.DataFrame, output_path: Path) -> Path:
    with plt.rc_context(_activation_publication_style()):
        # The dimensions mirror the near-square, two-panel raster embedded in
        # the final manuscript (2261x2355 px in the frozen Overleaf snapshot).
        figure, axes = plt.subplots(2, 1, figsize=(7.734, 7.554))
        x = np.arange(len(ACTIVATION_ORDER), dtype=float)
        width = 0.10

        for row, (model, title) in enumerate(
            (("MobileNetV2", "MobileNetV2"), ("ResNet18", "ResNet18"))
        ):
            axis = axes[row]
            model_data = data[data["Model"] == model]
            for index, accelerator in enumerate(NPU_ACCELERATORS):
                values = []
                for activation in ACTIVATION_ORDER:
                    selected = model_data[
                        (model_data["Accelerator"] == accelerator)
                        & (model_data["Activation"] == activation)
                    ]
                    values.append(0.0 if selected.empty else float(selected.iloc[0]["Speedup"]))
                offset = (index - len(NPU_ACCELERATORS) / 2.0 + 0.5) * width
                axis.bar(
                    x + offset,
                    values,
                    width,
                    color=ACTIVATION_COLORS[accelerator],
                    alpha=0.85,
                    edgecolor="#333333",
                    linewidth=0.30,
                    label=ACCELERATOR_DISPLAY_NAMES.get(accelerator, accelerator),
                    zorder=3,
                )

            positive = model_data.loc[model_data["Speedup"] > 0, "Speedup"]
            axis.set_yscale("log")
            axis.set_ylim(0.08, max(32.0, float(positive.max()) * 1.22))
            axis.set_ylabel("Speedup (log scale)")
            axis.set_xticks(x)
            axis.set_xticklabels(ACTIVATION_ORDER, rotation=45, ha="right")
            axis.axhline(1.0, color="#ff3333", linestyle="--", linewidth=1.33, alpha=0.85)
            axis.grid(axis="y", color="#cccccc", linewidth=0.53, alpha=0.60, zorder=0)
            for boundary in np.arange(-0.5, len(ACTIVATION_ORDER) + 0.5, 1.0):
                axis.axvline(boundary, color="#777777", linewidth=0.60, alpha=0.75, zorder=1)
            axis.set_xlim(-0.78, len(ACTIVATION_ORDER) - 0.22)
            axis.text(
                0.02,
                0.98,
                title,
                transform=axis.transAxes,
                fontsize=12,
                fontweight="bold",
                ha="left",
                va="top",
                bbox={
                    "boxstyle": "round,pad=0.19",
                    "facecolor": "wheat",
                    "edgecolor": "#999999",
                    "alpha": 0.45,
                },
                zorder=5,
            )

        axes[0].legend(loc="upper right", title="Hardware", framealpha=0.88)
        axes[1].set_xlabel("Activation Function")
        figure.subplots_adjust(
            left=0.105, right=0.985, bottom=0.090, top=0.985, hspace=0.35
        )
        figure.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.053,
            facecolor="white",
        )
        plt.close(figure)
    return output_path


def _render_activation_quality(data: pd.DataFrame, output_path: Path) -> Path:
    with plt.rc_context(_activation_publication_style()):
        # Long deployment-target labels otherwise make the heatmap markedly
        # narrower/taller than the frozen publication asset.
        figure, axes = plt.subplots(2, 1, figsize=(8.453, 7.183))
        for row, (model, ylabel) in enumerate(
            (
                ("MobileNetV2", "MobileNetV2 Activation"),
                ("ResNet18", "ResNet18 Activation"),
            )
        ):
            model_data = data[data["Model"] == model]
            heatmap = model_data.pivot_table(
                index="Activation",
                columns="Accelerator",
                values="RelativeAccuracyDropPct",
                aggfunc="mean",
            ).reindex(index=ACTIVATION_ORDER, columns=NPU_ACCELERATORS)
            heatmap = heatmap.rename(columns=ACCELERATOR_DISPLAY_NAMES)

            axis = axes[row]
            sns.heatmap(
                heatmap,
                annot=True,
                fmt=".1f",
                cmap="RdYlGn_r",
                center=0,
                vmin=-5,
                vmax=30,
                ax=axis,
                annot_kws={"fontsize": 10},
                cbar_kws={
                    "label": "Relative Accuracy Drop (%)",
                    "ticks": [-5, 0, 5, 10, 15, 20, 25, 30],
                    "pad": 0.045,
                    "shrink": 0.98,
                },
            )
            axis.set_xlabel("NPU Platform")
            axis.set_ylabel(ylabel)
            axis.set_xticklabels(axis.get_xticklabels(), rotation=45, ha="right")
            axis.set_yticklabels(axis.get_yticklabels(), rotation=0)
            colorbar = axis.collections[0].colorbar
            colorbar.ax.tick_params(labelsize=9.33)
            colorbar.set_label("Relative Accuracy Drop (%)", fontsize=12)

        figure.subplots_adjust(
            left=0.135, right=0.925, bottom=0.105, top=0.985, hspace=0.67
        )
        figure.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.053,
            facecolor="white",
        )
        plt.close(figure)
    return output_path


def render_activation_figures(
    speedup: pd.DataFrame,
    quality: pd.DataFrame,
    figures_dir: Path,
) -> list[Path]:
    """Render the two publication activation figures from plot-ready data."""

    speedup_path = figures_dir / "activation_speedup_comparison.png"
    quality_path = figures_dir / "combined_accuracy_analysis.png"
    return [
        _render_activation_speedup(speedup, speedup_path),
        _render_activation_quality(quality, quality_path),
    ]


def compute_feasibility_cases(
    single_stream: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Classify all intended model/stack outcomes into manuscript C1--C4."""

    cpu = single_stream[single_stream["accelerator_type"] == BASELINE_DEVICE].copy()
    _require(len(cpu) == CASE_TOTAL_MODELS, f"Expected 67 CPU models, found {len(cpu)}")
    _require(
        cpu["normalized_model"].nunique() == CASE_TOTAL_MODELS,
        "CPU model suite is not unique",
    )
    cpu_index = cpu.set_index("normalized_model", verify_integrity=True)
    indexed = single_stream.set_index(
        ["accelerator_type", "normalized_model"], verify_integrity=True
    )

    detailed_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for accelerator in CASE_ANALYSIS_NPUS:
        counts = {"C1": 0, "C2": 0, "C3": 0, "C4": 0}
        for model in sorted(cpu_index.index):
            cpu_row = cpu_index.loc[model]
            key = (accelerator, model)
            if key not in indexed.index:
                case = "C4"
                reason = "missing_deployment_record"
                device_accuracy = math.nan
                device_latency = math.nan
                drop_pct = math.nan
            else:
                row = indexed.loc[key]
                device_accuracy = float(row["accuracy"])
                device_latency = float(row["sample_latency_average"])
                baseline_accuracy = float(cpu_row["accuracy"])
                drop_pct = 100.0 * (baseline_accuracy - device_accuracy) / baseline_accuracy
                if device_accuracy < CASE_MIN_ABSOLUTE_ACCURACY:
                    case = "C4"
                    reason = "below_minimum_absolute_quality"
                elif drop_pct > CASE_TAU_ACCURACY_DROP_PCT:
                    case = "C3"
                    reason = "quality_tolerance_failure"
                elif device_latency <= float(cpu_row["sample_latency_average"]):
                    case = "C1"
                    reason = "feasible"
                else:
                    case = "C2"
                    reason = "latency_requirement_failure"

            counts[case] += 1
            detailed_rows.append(
                {
                    "Accelerator": accelerator,
                    "Model": model,
                    "Case": case,
                    "Reason": reason,
                    "CpuAccuracy": float(cpu_row["accuracy"]),
                    "DeviceAccuracy": device_accuracy,
                    "RelativeAccuracyDropPct": drop_pct,
                    "CpuLatencyMs": float(cpu_row["sample_latency_average"]),
                    "DeviceLatencyMs": device_latency,
                }
            )

        observed = tuple(counts[name] for name in ("C1", "C2", "C3", "C4"))
        _require(sum(observed) == CASE_TOTAL_MODELS, f"{accelerator}: case total is not 67")
        _require(
            observed == EXPECTED_CASE_COUNTS[accelerator],
            f"{accelerator}: manuscript case counts changed: {observed}",
        )
        summary_rows.append({"Accelerator": accelerator, **counts})

    return pd.DataFrame(summary_rows), pd.DataFrame(detailed_rows)


def compute_scenario_dependence(
    single_stream: pd.DataFrame,
    offline: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Compute scenario medians on the strict 56-model common set.

    Section 4.2.2 of the submitted manuscript discusses the 67-model suite
    without naming this subset. The displayed numbers are medians over the 56 models
    with both scenarios present on every reported target.  The returned audit
    records that mismatch explicitly instead of silently changing policy.
    """

    reported_targets = (BASELINE_DEVICE, *SCENARIO_DEVICE_ORDER)
    single_index = single_stream.set_index(
        ["accelerator_type", "normalized_model"], verify_integrity=True
    )
    offline_index = offline.set_index(
        ["accelerator_type", "normalized_model"], verify_integrity=True
    )

    per_target_sets = []
    for target in reported_targets:
        single_models = {
            model for device, model in single_index.index if device == target
        }
        offline_models = {
            model for device, model in offline_index.index if device == target
        }
        per_target_sets.append(single_models & offline_models)
    common_models = sorted(set.intersection(*per_target_sets))
    _require(len(common_models) == 56, f"Expected 56 strict common models, found {len(common_models)}")

    cpu_models = sorted(
        model for device, model in single_index.index if device == BASELINE_DEVICE
    )
    _require(len(cpu_models) == CASE_TOTAL_MODELS, "CPU scenario suite is not 67 models")

    summary_rows: list[dict[str, Any]] = []
    full_precision_rows: list[dict[str, Any]] = []
    for target in SCENARIO_DEVICE_ORDER:
        single_speedups = [
            float(single_index.loc[(BASELINE_DEVICE, model), "sample_latency_average"])
            / float(single_index.loc[(target, model), "sample_latency_average"])
            for model in common_models
        ]
        offline_speedups = [
            float(offline_index.loc[(target, model), "samples_per_second"])
            / float(offline_index.loc[(BASELINE_DEVICE, model), "samples_per_second"])
            for model in common_models
        ]
        single_median = float(np.median(np.asarray(single_speedups, dtype=float)))
        offline_median = float(np.median(np.asarray(offline_speedups, dtype=float)))
        displayed = (round(single_median, 1), round(offline_median, 1))
        _require(
            displayed == EXPECTED_SCENARIO_DISPLAY[target],
            f"{target}: displayed scenario medians changed: {displayed}",
        )
        summary_rows.append(
            {
                "Accelerator": target,
                "SingleStreamSpeedup": displayed[0],
                "OfflineSpeedup": displayed[1],
            }
        )
        full_precision_rows.append(
            {
                "Accelerator": target,
                "CommonModelCount": len(common_models),
                "MedianSingleStreamSpeedup": single_median,
                "MedianOfflineSpeedup": offline_median,
            }
        )

    membership_rows: list[dict[str, Any]] = []
    for model in cpu_models:
        missing = []
        for target in reported_targets:
            if (target, model) not in single_index.index:
                missing.append(f"{target}:Single-Stream")
            if (target, model) not in offline_index.index:
                missing.append(f"{target}:Offline")
        membership_rows.append(
            {
                "Model": model,
                "Membership": "included" if model in common_models else "excluded",
                "MissingMeasurements": "|".join(missing),
            }
        )

    audit = {
        "aggregation_policy": (
            "Intersection of models with positive Single-Stream and Offline "
            "measurements on the CPU reference and all six non-CPU targets; "
            "missing deployments are not encoded as zero."
        ),
        "actual_common_model_count": len(common_models),
        "manuscript_context_model_count": CASE_TOTAL_MODELS,
        "actual_strict_common_model_count": len(common_models),
        "cpu_base_suite_model_count": len(cpu_models),
        "excluded_model_count": len(cpu_models) - len(common_models),
        "included_models": common_models,
        "excluded_models": [model for model in cpu_models if model not in common_models],
        "known_manuscript_metadata_mismatch": {
            "manuscript_context_model_count": 67,
            "actual_model_count_used_for_displayed_values": len(common_models),
            "status": "remaining_population_ambiguity_in_submitted_pdf",
            "manuscript_location": "Section 4.2.2, page 9 (Table 5 discussion)",
        },
        "full_precision_results": full_precision_rows,
    }
    return pd.DataFrame(summary_rows), pd.DataFrame(membership_rows), audit


def _parse_resolution(values: pd.Series, source_name: str) -> pd.Series:
    parsed = values.astype("string").str.extract(
        r"(?i)(?:input_?)?resolution:(\d+)$", expand=False
    )
    parsed = pd.to_numeric(parsed, errors="coerce")
    _require(parsed.notna().all(), f"{source_name}: malformed input_resolution")
    return parsed.astype(int)


def _expected_resolution_keys() -> pd.DataFrame:
    rows = itertools.product(ALL_ACCELERATORS, MODEL_RAW_ORDER, RESOLUTION_ORDER)
    return pd.DataFrame(rows, columns=RESOLUTION_JOIN_KEY)


def _load_resolution_scenario(
    repo_root: Path,
    scenario: str,
) -> tuple[pd.DataFrame, Path]:
    input_dir = repo_root / "data" / "classification" / "resolution"
    if scenario == "Single-Stream":
        path = input_dir / "single_stream.csv"
        columns = RESOLUTION_SINGLE_COLUMNS
        metric = "sample_latency_average"
    elif scenario == "Offline":
        path = input_dir / "offline.csv"
        columns = RESOLUTION_OFFLINE_COLUMNS
        metric = "samples_per_second"
    else:
        raise ValueError(f"Unsupported resolution scenario: {scenario}")

    frame = _read_csv_exact(path, columns).copy()
    _require(frame["task"].eq("Image Classification").all(), f"{path.name}: mixed tasks")
    _require(frame["scenario"].eq(scenario).all(), f"{path.name}: mixed scenarios")
    frame["source_line"] = np.arange(len(frame), dtype=int) + 2
    frame["resolution"] = _parse_resolution(frame["input_resolution"], path.name)
    frame["model"] = frame["benchmark_model"].map(MODEL_RAW_TO_LABEL)
    _require(frame["model"].notna().all(), f"{path.name}: unknown model")
    _require(set(frame["accelerator_type"]) == set(ALL_ACCELERATORS), f"{path.name}: device set")
    _require(set(frame["resolution"]) == set(RESOLUTION_ORDER), f"{path.name}: resolution set")

    for column in ("accuracy", metric):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
        _require(frame[column].notna().all(), f"{path.name}: non-numeric {column}")
        _require(np.isfinite(frame[column].to_numpy(dtype=float)).all(), f"{path.name}: non-finite {column}")
    _require(frame["accuracy"].between(0, 100).all(), f"{path.name}: accuracy range")
    _require((frame[metric] > 0).all(), f"{path.name}: non-positive {metric}")
    _require(not frame.duplicated(RESOLUTION_JOIN_KEY).any(), f"{path.name}: duplicate key")

    comparison = _expected_resolution_keys().merge(
        frame[RESOLUTION_JOIN_KEY],
        on=RESOLUTION_JOIN_KEY,
        how="outer",
        indicator=True,
        validate="one_to_one",
    )
    _require(
        comparison["_merge"].eq("both").all(),
        f"{path.name}: incomplete or unexpected key matrix",
    )
    _require(len(frame) == 546, f"{path.name}: expected 546 rows, got {len(frame)}")
    return frame, path


def compute_resolution_analysis(
    repo_root: Path,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Build the exact one-to-one matched resolution plot data."""

    single, single_path = _load_resolution_scenario(repo_root, "Single-Stream")
    offline, offline_path = _load_resolution_scenario(repo_root, "Offline")

    single_plot = single[
        RESOLUTION_JOIN_KEY
        + ["model", "accuracy", "sample_latency_average", "source_line"]
    ].rename(
        columns={
            "accuracy": "single_stream_accuracy",
            "sample_latency_average": "single_stream_latency_ms",
            "source_line": "single_stream_source_line",
        }
    )
    offline_plot = offline[
        RESOLUTION_JOIN_KEY + ["accuracy", "samples_per_second", "source_line"]
    ].rename(
        columns={
            "accuracy": "offline_accuracy",
            "samples_per_second": "offline_throughput_sps",
            "source_line": "offline_source_line",
        }
    )
    merged = single_plot.merge(
        offline_plot, on=RESOLUTION_JOIN_KEY, how="inner", validate="one_to_one"
    )
    _require(len(merged) == 546, f"Resolution join yielded {len(merged)} rows")

    baseline = merged[merged["resolution"] == BASELINE_RESOLUTION][
        ["accelerator_type", "benchmark_model", "single_stream_latency_ms"]
    ].rename(columns={"single_stream_latency_ms": "baseline_latency_ms"})
    _require(len(baseline) == 21, "Resolution baseline should contain 21 keys")
    merged = merged.merge(
        baseline,
        on=["accelerator_type", "benchmark_model"],
        how="left",
        validate="many_to_one",
    )
    _require(merged["baseline_latency_ms"].notna().all(), "Missing r0 latency")

    merged["latency_scaling"] = (
        merged["single_stream_latency_ms"] / merged["baseline_latency_ms"]
    )
    merged["single_stream_throughput_sps"] = 1000.0 / merged["single_stream_latency_ms"]
    merged["offline_to_single_stream_gain"] = (
        merged["offline_throughput_sps"] / merged["single_stream_throughput_sps"]
    )
    merged["quadratic_scaling"] = (
        merged["resolution"] / float(BASELINE_RESOLUTION)
    ) ** 2

    latency_check = (
        merged["single_stream_latency_ms"].to_numpy()
        / merged["baseline_latency_ms"].to_numpy()
    )
    gain_check = (
        merged["offline_throughput_sps"].to_numpy()
        * merged["single_stream_latency_ms"].to_numpy()
        / 1000.0
    )
    _require(
        np.allclose(merged["latency_scaling"], latency_check, rtol=1e-13, atol=1e-13),
        "Resolution latency-scaling audit failed",
    )
    _require(
        np.allclose(
            merged["offline_to_single_stream_gain"], gain_check, rtol=1e-13, atol=1e-13
        ),
        "Resolution Offline-gain audit failed",
    )
    _require(
        np.allclose(
            merged.loc[merged["resolution"] == BASELINE_RESOLUTION, "latency_scaling"],
            1.0,
            rtol=0.0,
            atol=1e-13,
        ),
        "Resolution r0 normalization failed",
    )

    merged["accelerator_type"] = pd.Categorical(
        merged["accelerator_type"], categories=ALL_ACCELERATORS, ordered=True
    )
    merged["model"] = pd.Categorical(merged["model"], categories=MODEL_ORDER, ordered=True)
    merged = merged.sort_values(["model", "accelerator_type", "resolution"]).reset_index(drop=True)
    merged["accelerator_type"] = merged["accelerator_type"].astype(str)
    merged["model"] = merged["model"].astype(str)
    hashes = {
        _relative(single_path, repo_root): _sha256(single_path),
        _relative(offline_path, repo_root): _sha256(offline_path),
    }
    return merged, hashes


def _resolution_legend() -> list[Line2D]:
    handles = [
        Line2D(
            [0],
            [0],
            color=ACCELERATOR_COLORS[device],
            marker=ACCELERATOR_MARKERS[device],
            markeredgecolor="white",
            markeredgewidth=0.2,
            linewidth=0.7,
            label=ACCELERATOR_DISPLAY_NAMES[device],
        )
        for device in ALL_ACCELERATORS
    ]
    return [handles[index] for index in (0, 3, 6, 1, 4, 2, 5)]


def render_resolution_figure(data: pd.DataFrame, output_path: Path) -> Path:
    """Render the 2x3 vector figure at the manuscript's single-column width."""

    style = {
        "font.family": "DejaVu Sans",
        "font.size": 7.0,
        "axes.labelsize": 7.0,
        "axes.titlesize": 7.5,
        "xtick.labelsize": 6.0,
        "ytick.labelsize": 6.0,
        "xtick.major.pad": 2.0,
        "ytick.major.pad": 2.0,
        "xtick.major.size": 2.0,
        "ytick.major.size": 2.0,
        "legend.fontsize": 6.0,
        "lines.linewidth": 0.65,
        "lines.markersize": 1.8,
        "axes.linewidth": 0.45,
        "pdf.fonttype": 42,
        "pdf.compression": 0,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
        "savefig.facecolor": "white",
    }
    with plt.rc_context(style):
        # CAS double-column manuscript: 173.8 mm text width, 18 TeX pt gutter.
        column_width = (173.8 / 25.4 - 18 / 72.27) / 2
        figure, axes = plt.subplots(2, 3, figsize=(column_width, 3.9), sharex=True, sharey="row")
        scaling_min = min(data["latency_scaling"].min(), data["quadratic_scaling"].min())
        scaling_max = max(data["latency_scaling"].max(), data["quadratic_scaling"].max())
        gain_max = float(data["offline_to_single_stream_gain"].max())
        reference_resolution = np.asarray(RESOLUTION_ORDER, dtype=float)
        quadratic = (reference_resolution / float(BASELINE_RESOLUTION)) ** 2

        for column, model in enumerate(MODEL_ORDER):
            top = axes[0, column]
            bottom = axes[1, column]
            subset = data[data["model"] == model]
            for device in ALL_ACCELERATORS:
                values = subset[subset["accelerator_type"] == device].sort_values("resolution")
                _require(len(values) == 26, f"Incomplete curve: {device}, {model}")
                common = {
                    "color": ACCELERATOR_COLORS[device],
                    "marker": ACCELERATOR_MARKERS[device],
                    "markeredgecolor": "white",
                    "markeredgewidth": 0.15,
                    "markevery": 2,
                    "zorder": 3,
                }
                top.plot(values["resolution"], values["latency_scaling"], **common)
                bottom.plot(
                    values["resolution"], values["offline_to_single_stream_gain"], **common
                )

            top.plot(
                reference_resolution,
                quadratic,
                color="#555555",
                linestyle="--",
                linewidth=0.6,
                zorder=2,
            )
            bottom.axhline(1.0, color="#555555", linestyle="--", linewidth=0.5, zorder=2)
            for row, axis in enumerate((top, bottom)):
                axis.axvline(
                    BASELINE_RESOLUTION,
                    color="#A8A8A8",
                    linestyle=":",
                    linewidth=0.4,
                    zorder=1,
                )
                axis.grid(axis="y", color="#D2D2D2", linewidth=0.3, alpha=0.78, zorder=0)
                axis.spines[["top", "right"]].set_visible(False)
                axis.set_xlim(43, 453)
                # Keep the intermediate tick marks without crowding their text.
                axis.set_xticks([48, 224, 448])
                axis.set_xticks([112, 336], minor=True)
                panel = chr(ord("a") + row * 3 + column)
                axis.text(
                    0.025 if row == 0 else 0.97,
                    0.96,
                    f"({panel})",
                    transform=axis.transAxes,
                    ha="left" if row == 0 else "right",
                    va="top",
                    fontweight="bold",
                    fontsize=6.5,
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 0.8},
                    zorder=5,
                )
            top.set_title(model, pad=3.5, fontweight="bold")

        axes[0, 0].set_yscale("log")
        axes[0, 0].set_ylim(scaling_min * 0.78, scaling_max * 1.22)
        axes[1, 0].set_ylim(0.0, gain_max * 1.08)
        axes[0, 0].set_ylabel("Latency scaling\n" + r"$L(r)/L(r_0)$", labelpad=2)
        axes[1, 0].set_ylabel("Offline/Single-Stream\n" + r"gain, $\eta(r)$", labelpad=2)
        figure.supxlabel("Input resolution (pixels)", x=0.575, y=0.025, fontsize=7)
        figure.legend(
            handles=_resolution_legend(),
            loc="upper center",
            bbox_to_anchor=(0.5, 0.99),
            ncol=3,
            frameon=False,
            columnspacing=0.8,
            handlelength=1.2,
            handletextpad=0.35,
        )
        figure.subplots_adjust(
            left=0.175,
            right=0.97,
            bottom=0.105,
            top=0.82,
            wspace=0.23,
            hspace=0.16,
        )
        figure.savefig(
            output_path,
            bbox_inches=None,
            metadata={"Creator": "AI-MicroBMT analysis", "CreationDate": None, "ModDate": None},
        )
        figure.savefig(output_path.with_suffix(".png"), bbox_inches=None, dpi=300)
        plt.close(figure)
    return output_path


def run(repo_root: Path) -> list[Path]:
    """Reproduce all classification figures, tables, and supporting audits."""

    repo_root = Path(repo_root).resolve()
    figures_dir = repo_root / "artifacts" / "figures"
    tables_dir = repo_root / "artifacts" / "tables"
    audits_dir = repo_root / "artifacts" / "audits"
    for directory in (figures_dir, tables_dir, audits_dir):
        directory.mkdir(parents=True, exist_ok=True)

    single_stream = _load_base_scenario(repo_root, "Single-Stream")
    offline = _load_base_scenario(repo_root, "Offline")

    activation_speedup, activation_quality = compute_activation_analysis(single_stream)
    activation_legacy_audits = _build_activation_legacy_audits(
        activation_speedup, activation_quality
    )
    case_summary, case_details = compute_feasibility_cases(single_stream)
    scenario_summary, scenario_membership, scenario_audit = compute_scenario_dependence(
        single_stream, offline
    )
    resolution_data, resolution_hashes = compute_resolution_analysis(repo_root)

    paths: list[Path] = []
    paths.extend(render_activation_figures(activation_speedup, activation_quality, figures_dir))
    paths.append(
        render_resolution_figure(
            resolution_data, figures_dir / "resolution_scaling_combined.pdf"
        )
    )
    paths.append(figures_dir / "resolution_scaling_combined.png")

    paths.append(
        _write_frame(case_summary, tables_dir / "case_breakdown_67.csv", float_format=None)
    )
    paths.append(
        _write_frame(
            scenario_summary,
            tables_dir / "scenario_dependence.csv",
            float_format="%.1f",
        )
    )

    paths.append(
        _write_frame(
            activation_speedup,
            audits_dir / "activation_speedup_plot_data.csv",
        )
    )
    paths.append(
        _write_frame(
            activation_quality,
            audits_dir / "activation_accuracy_drop_plot_data.csv",
        )
    )
    for filename, frame in activation_legacy_audits.items():
        paths.append(
            _write_frame(
                frame,
                audits_dir / filename,
                # Match the publication-era pandas CSV serialization, which
                # retained full floats in detailed data and explicit -0.0 in
                # rounded summaries.
                float_format=None,
            )
        )
    paths.append(
        _write_json(
            audits_dir / "activation_audit.json",
            {
                "activation_order": list(ACTIVATION_ORDER),
                "models": ["MobileNetV2", "ResNet18"],
                "npu_targets": list(NPU_ACCELERATORS),
                "speedup_rows": len(activation_speedup),
                "quality_rows": len(activation_quality),
                "formulae": {
                    "speedup": "CPU latency / deployment-target latency",
                    "relative_accuracy_drop_pct": (
                        "100 * (CPU accuracy - deployment-target accuracy) / CPU accuracy"
                    ),
                },
            },
        )
    )
    paths.append(
        _write_frame(case_details, audits_dir / "case_breakdown_67_details.csv")
    )
    paths.append(
        _write_json(
            audits_dir / "case_breakdown_67_audit.json",
            {
                "intended_model_count": CASE_TOTAL_MODELS,
                "candidate_order": list(CASE_ANALYSIS_NPUS),
                "gate": {
                    "theta_speedup": 1.0,
                    "tau_accuracy_drop_pct": CASE_TAU_ACCURACY_DROP_PCT,
                    "minimum_absolute_accuracy_pct": CASE_MIN_ABSOLUTE_ACCURACY,
                },
                "expected_and_observed_counts": {
                    row["Accelerator"]: [row["C1"], row["C2"], row["C3"], row["C4"]]
                    for row in case_summary.to_dict(orient="records")
                },
            },
        )
    )
    paths.append(
        _write_frame(
            scenario_membership,
            audits_dir / "scenario_model_membership.csv",
            float_format=None,
        )
    )
    scenario_input_paths = [
        *single_stream.attrs.get("input_paths", []),
        *offline.attrs.get("input_paths", []),
    ]
    scenario_audit["input_sha256"] = {
        _relative(path, repo_root): _sha256(path) for path in scenario_input_paths
    }
    paths.append(
        _write_json(audits_dir / "scenario_dependence_audit.json", scenario_audit)
    )
    paths.append(
        _write_json(audits_dir / "scenario_common_set_audit.json", scenario_audit)
    )
    paths.append(
        _write_frame(
            resolution_data,
            audits_dir / "resolution_scaling_combined_data.csv",
        )
    )
    paths.append(
        _write_json(
            audits_dir / "resolution_scaling_audit.json",
            {
                "input_sha256": resolution_hashes,
                "matched_rows": len(resolution_data),
                "matrix": {
                    "deployment_stacks": len(ALL_ACCELERATORS),
                    "models": len(MODEL_ORDER),
                    "resolutions": len(RESOLUTION_ORDER),
                },
                "baseline_resolution": BASELINE_RESOLUTION,
                "formulae": {
                    "latency_scaling": "L(d,m,r) / L(d,m,224)",
                    "offline_to_single_stream_gain": (
                        "Q_offline(d,m,r) / (1000 / L_single_stream(d,m,r))"
                    ),
                },
                "model_ranges": {
                    model: {
                        "latency_scaling_min": float(
                            resolution_data.loc[
                                resolution_data["model"] == model, "latency_scaling"
                            ].min()
                        ),
                        "latency_scaling_max": float(
                            resolution_data.loc[
                                resolution_data["model"] == model, "latency_scaling"
                            ].max()
                        ),
                        "offline_gain_min": float(
                            resolution_data.loc[
                                resolution_data["model"] == model,
                                "offline_to_single_stream_gain",
                            ].min()
                        ),
                        "offline_gain_max": float(
                            resolution_data.loc[
                                resolution_data["model"] == model,
                                "offline_to_single_stream_gain",
                            ].max()
                        ),
                    }
                    for model in MODEL_ORDER
                },
            },
        )
    )
    return paths


__all__ = [
    "DataValidationError",
    "compute_activation_analysis",
    "compute_feasibility_cases",
    "compute_resolution_analysis",
    "compute_scenario_dependence",
    "render_activation_figures",
    "render_resolution_figure",
    "run",
]

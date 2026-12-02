"""Reproduce the classification analyses used by the AI-MicroBMT paper.

The module deliberately separates numerical calculation from rendering.  All
inputs are immutable, compact benchmark exports below ``data/classification``;
all outputs are written below ``artifacts``.  No result from another checkout
or from the manuscript directory is consumed.

Public entry point
------------------
``run(repo_root)`` reproduces the two activation-sweep figures, the
67-workload feasibility table, the strict
common-set scenario table, and their numerical/provenance audits.
"""

from __future__ import annotations

import hashlib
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

from .config import (
    ACCELERATOR_COLORS,
    ACCELERATOR_DISPLAY_NAMES,
    ACTIVATION_NAMES,
    ALL_ACCELERATORS,
    BASELINE_DEVICE,
    CASE_ANALYSIS_NPUS,
    CASE_MIN_ABSOLUTE_ACCURACY,
    CASE_TAU_ACCURACY_DROP_PCT,
    CASE_TOTAL_MODELS,
    PAPER_CONFIG,
    MODEL_NAME_STRIP_SUFFIXES,
    NPU_ACCELERATORS,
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

SCENARIO_DEVICE_ORDER = NPU_ACCELERATORS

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
        set(result["accelerator_type"]) == (set(ALL_ACCELERATORS) | (set(PAPER_CONFIG["host_cpus"].values()) if scenario == "Single-Stream" else set())),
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
    npu = selected[selected["accelerator_type"].isin(NPU_ACCELERATORS)].merge(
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


def _render_activation_speedup(data: pd.DataFrame, output_path: Path) -> Path:
    figure, axes = plt.subplots(2, 1, figsize=(4.85, 3.55), sharex=True, sharey=True)
    x = np.arange(len(ACTIVATION_ORDER))
    width = 0.14
    for axis, model in zip(axes, ACTIVATION_FAMILIES.values()):
        panel = data[data["Model"].eq(model)].pivot(index="Activation", columns="Accelerator", values="Speedup")
        for j, device in enumerate(NPU_ACCELERATORS):
            values = panel[device].reindex(ACTIVATION_ORDER)
            offset = width * (j - (len(NPU_ACCELERATORS) - 1) / 2)
            axis.bar(x + offset, values, width, color=ACCELERATOR_COLORS[device],
                     label=ACCELERATOR_DISPLAY_NAMES[device], zorder=2)
        axis.set_title("ResNet-18" if model == "ResNet18" else model, fontsize=9, loc="left", pad=2)
        axis.set_yscale("log")
        axis.set_ylabel("Speedup (fold)", fontsize=9)
        axis.axhline(1, color="#222222", linestyle="--", linewidth=0.7, zorder=3)
        axis.grid(axis="y", linewidth=0.4, alpha=.45)
        axis.tick_params(labelsize=8)
        axis.spines[["right", "top"]].set_visible(False)
    axes[1].set_xticks(x, labels=ACTIVATION_ORDER, rotation=45, ha="right")
    axes[0].set_ylim(min(0.08, data["Speedup"].min() * .8), data["Speedup"].max() * 1.4)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3,
                  frameon=False, fontsize=7.2, columnspacing=0.9, handlelength=1)
    figure.subplots_adjust(left=.135, right=.985, top=.82, bottom=.22, hspace=.38)
    figure.savefig(output_path, dpi=420, facecolor="white")
    plt.close(figure)
    return output_path


def _render_activation_quality(data: pd.DataFrame, output_path: Path) -> Path:
    from matplotlib.colors import SymLogNorm
    figure, axes = plt.subplots(2, 1, figsize=(4.85, 3.85), sharex=True)
    maximum = max(100, data["RelativeAccuracyDropPct"].max())
    minimum = min(-4, data["RelativeAccuracyDropPct"].min())
    norm = SymLogNorm(linthresh=4, vmin=minimum, vmax=maximum)
    for axis, model in zip(axes, ACTIVATION_FAMILIES.values()):
        panel = data[data["Model"].eq(model)].pivot(index="Accelerator", columns="Activation",
                                                    values="RelativeAccuracyDropPct")
        panel = panel.reindex(index=NPU_ACCELERATORS, columns=ACTIVATION_ORDER)
        panel.index = [ACCELERATOR_DISPLAY_NAMES[device] for device in panel.index]
        sns.heatmap(panel, ax=axis, annot=True, fmt=".1f", annot_kws={"fontsize": 7.0},
                    norm=norm, cmap="YlOrRd", cbar=False, linewidths=.25, linecolor="white")
        axis.set_title("ResNet-18" if model == "ResNet18" else model, fontsize=9, loc="left", pad=3)
        axis.set(xlabel="", ylabel="")
        axis.tick_params(length=0, labelsize=7.7)
        axis.set_yticklabels(axis.get_yticklabels(), rotation=0)
    axes[1].set_xticklabels(ACTIVATION_ORDER, rotation=45, ha="right")
    figure.subplots_adjust(left=.275, right=.985, top=.94, bottom=.28, hspace=.30)
    color_axis = figure.add_axes([.32,.072,.60,.024])
    colorbar = figure.colorbar(axes[0].collections[0], cax=color_axis, orientation="horizontal",
                               ticks=[-4, 0, 4, 10, 25, 50, 100])
    colorbar.ax.set_xticklabels(["-4", "0", "4", "10", "25", "50", "100"])
    colorbar.ax.tick_params(labelsize=7, length=2)
    colorbar.set_label("Relative Top-1 loss (%)", fontsize=8, labelpad=1)
    figure.savefig(output_path, dpi=420, facecolor="white")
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
        summary_rows.append({"Accelerator": accelerator, **counts})

    return pd.DataFrame(summary_rows), pd.DataFrame(detailed_rows)


def compute_scenario_dependence(
    single_stream: pd.DataFrame,
    offline: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Median of matched per-model gains on the measured-common support."""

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
        "full_precision_results": full_precision_rows,
    }
    return pd.DataFrame(summary_rows), pd.DataFrame(membership_rows), audit


def run(repo_root: Path, artifact_root: Path | None = None) -> list[Path]:
    """Reproduce all classification figures, tables, and supporting audits."""

    repo_root = Path(repo_root).resolve()
    output = Path(artifact_root) if artifact_root else repo_root / "artifacts" / "revision"
    figures_dir = output / "figures"
    tables_dir = output / "tables"
    audits_dir = output / "audits"
    for directory in (figures_dir, tables_dir, audits_dir):
        directory.mkdir(parents=True, exist_ok=True)

    single_stream = _load_base_scenario(repo_root, "Single-Stream")
    offline = _load_base_scenario(repo_root, "Offline")

    activation_speedup, activation_quality = compute_activation_analysis(single_stream)
    case_summary, case_details = compute_feasibility_cases(single_stream)
    scenario_summary, scenario_membership, scenario_audit = compute_scenario_dependence(
        single_stream, offline
    )

    paths: list[Path] = []
    paths.extend(render_activation_figures(activation_speedup, activation_quality, figures_dir))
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
    return paths


__all__ = [
    "DataValidationError",
    "compute_activation_analysis",
    "compute_feasibility_cases",
    "compute_scenario_dependence",
    "render_activation_figures",
    "run",
]

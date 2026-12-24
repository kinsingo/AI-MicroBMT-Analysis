#!/usr/bin/env python3
"""Reproducibly compute the selective fixed-N concurrency component S5.

This analysis is deliberately separate from the Classification and Object
Detection pipelines.  It reads their compact CSV exports but never rewrites
them.  Paths are resolved from this file, so the script can run from any
working directory and needs only the Python standard library.

Definition
----------
For deployment stack d, selected workload t, and N in {2, 3, 4, 8}::

    Q(d,t,1) = 1000 / Single-Stream latency_ms
    E(d,t,N) = Q(d,t,N) / (N * Q(d,t,1))
    e_hat(d,t,N) = min(1, max(0, E(d,t,N)))
    S5(d; T) = mean_{t in T, N in {2,3,4,8}} e_hat(d,t,N)

The canonical UDS task-quality rule is applied within the same stack/model:
the fixed-N quality must be at least 15%, and its relative degradation from
the matched N=1 result must not exceed 4%. An evaluated non-positive,
non-finite, or quality-incompatible fixed-N cell contributes zero. An absent
baseline or fixed-N record is not evaluated (NE); it makes the intended
device aggregate unavailable without changing its denominator.
Offline throughput is joined only to report Q(N)/Q_off; it is never treated as
an N value or used in S5.
"""

from __future__ import annotations

import csv
import hashlib
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median
from typing import Any, Iterable, Sequence

from .paper_config import load as load_paper_config
from .base_scores import quality_within_tolerance
from .config import ACCELERATOR_DISPLAY_NAMES as DEVICE_LABELS


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
DATA_ROOT = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "revision" / "concurrency"
FIGURE_DIR = PROJECT_ROOT / "artifacts" / "revision" / "figures"

PAPER_CONFIG = load_paper_config()
N_LEVELS = tuple(PAPER_CONFIG["classification"]["fixed_n"]["levels"])
QUALITY_DROP_TOLERANCE_PCT = PAPER_CONFIG["feasibility_gate"]["tau_accuracy_drop_pct"]
MIN_ABSOLUTE_QUALITY_PCT = PAPER_CONFIG["feasibility_gate"]["minimum_absolute_quality_pct"]
FLOAT_TOLERANCE = 1e-12

CLASSIFICATION_DEVICES = tuple(PAPER_CONFIG["uds"]["cohort_devices"])
DETECTION_DEVICES = tuple(PAPER_CONFIG["detection"]["cohort_devices"])


CLASSIFICATION_MODELS = (
    "mobilenetv2_w1_0",
    "resnet50_w1_0",
    "resnet101_w1_0",
)
CLASSIFICATION_MODEL_LABELS = {
    "mobilenetv2_w1_0": "MobileNetV2",
    "resnet50_w1_0": "ResNet-50",
    "resnet101_w1_0": "ResNet-101",
}
DETECTION_MODELS = ("yolov5su", "yolov8n", "yolov8s", "yolov8m", "yolo11s")
DETECTION_MODEL_LABELS = {
    "yolov5su": "YOLOv5u-S",
    "yolov8n": "YOLOv8-N",
    "yolov8s": "YOLOv8-S",
    "yolov8m": "YOLOv8-M",
    "yolo11s": "YOLO11-S",
}
BROAD_DETECTION_MODELS = (
    "yolov5nu", "yolov5su", "yolov5mu",
    "yolov7", "yolov7x",
    "yolov8n", "yolov8s", "yolov8m",
    "yolov9t", "yolov9s", "yolov9m",
    "yolov10n", "yolov10s", "yolov10m",
    "yolo11n", "yolo11s", "yolo11m",
    "yolo12n", "yolo12s", "yolo12m",
)


class ValidationError(RuntimeError):
    """Raised when an input is ambiguous rather than silently guessed."""


@dataclass(frozen=True)
class DatasetSpec:
    task: str
    resolution: int
    devices: tuple[str, ...]
    models: tuple[str, ...]
    model_labels: dict[str, str]
    single_quality_col: str
    multi_quality_col: str
    offline_quality_col: str


CLASSIFICATION_SPEC = DatasetSpec(
    task="Classification",
    resolution=224,
    devices=CLASSIFICATION_DEVICES,
    models=CLASSIFICATION_MODELS,
    model_labels=CLASSIFICATION_MODEL_LABELS,
    single_quality_col="accuracy",
    multi_quality_col="accuracy",
    offline_quality_col="accuracy",
)
DETECTION_SPEC = DatasetSpec(
    task="Object Detection",
    resolution=640,
    devices=DETECTION_DEVICES,
    models=DETECTION_MODELS,
    model_labels=DETECTION_MODEL_LABELS,
    single_quality_col="mAP50",
    multi_quality_col="mAP_50",
    offline_quality_col="mAP50",
)


def relative_path(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv_exact(path: Path, expected_header: Sequence[str]) -> tuple[list[dict[str, str]], int]:
    """Read a CSV while explicitly auditing empty trailing export columns."""

    if not path.is_file():
        raise ValidationError(f"Missing input: {path}")
    records: list[dict[str, str]] = []
    ignored_empty_columns = 0
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ValidationError(f"Empty CSV: {path}") from exc
        active_indices = [i for i, value in enumerate(header) if value.strip()]
        active_header = [header[i].strip() for i in active_indices]
        if active_header != list(expected_header):
            raise ValidationError(
                f"{path.name}: schema mismatch; expected {list(expected_header)}, got {active_header}"
            )
        ignored_empty_columns = len(header) - len(active_indices)
        for source_line, values in enumerate(reader, start=2):
            if len(values) < len(header):
                values += [""] * (len(header) - len(values))
            if len(values) > len(header):
                raise ValidationError(f"{path.name}:{source_line}: more fields than header columns")
            for index, name in enumerate(header):
                if not name.strip() and values[index].strip():
                    raise ValidationError(
                        f"{path.name}:{source_line}: ignored unnamed column contains data"
                    )
            row = {header[i].strip(): values[i].strip() for i in active_indices}
            row["_source_line"] = str(source_line)
            row["_source_file"] = relative_path(path)
            records.append(row)
    return records, ignored_empty_columns


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow({name: csv_value(row.get(name)) for name in fieldnames})


def csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if not math.isfinite(value):
            return ""
        return f"{value:.12g}"
    return value


def number(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def require_unique(
    rows: Iterable[dict[str, str]], key_names: Sequence[str], source_name: str
) -> dict[tuple[str, ...], dict[str, str]]:
    result: dict[tuple[str, ...], dict[str, str]] = {}
    duplicates: list[tuple[str, ...]] = []
    for row in rows:
        key = tuple(row[name] for name in key_names)
        if key in result:
            duplicates.append(key)
        result[key] = row
    if duplicates:
        raise ValidationError(f"{source_name}: duplicate normalized keys: {duplicates[:5]}")
    return result


def normalize_detection_model(value: str) -> str:
    name = value.strip()
    suffixes = (
        "_opset12_bgr2rgb_normalized_quantized_model_compiled",
        "_bgr2rgb_normalized_quantized_model_compiled",
        "_dynamic_batch_opset12",
        "_dynamic_batch",
        "_opset12",
        "_opset13",
        "_opset14",
    )
    while True:
        for suffix in suffixes:
            if name.endswith(suffix):
                name = name[: -len(suffix)]
                break
        else:
            return name


def validate_common_fields(rows: Iterable[dict[str, str]], *, task: str, scenario: str) -> None:
    bad = [
        int(row["_source_line"])
        for row in rows
        if row["task"] != task or row["scenario"] != scenario
    ]
    if bad:
        raise ValidationError(f"{scenario}: unexpected task/scenario at lines {bad[:10]}")


def load_fixed_n(spec: DatasetSpec, task_key: str, base_families: Sequence[str]):
    """Join measured N cells to the matching model/device in the base SS and Offline files."""
    directory = DATA_ROOT / task_key
    task = "Image Classification" if task_key == "classification" else "Object Detection"
    source_notes = []
    measurements = {}
    for scenario, suffix, quality, metric in (
        ("Single-Stream", "single_stream", spec.single_quality_col, "sample_latency_average"),
        ("Offline", "offline", spec.offline_quality_col, "samples_per_second"),
        ("Multi-Stream", "multi_stream", spec.multi_quality_col, "samples_per_second"),
    ):
        is_fixed = scenario == "Multi-Stream"
        paths = ([directory / "fixed_n" / "multi_stream.csv"] if is_fixed else
                 [directory / "base" / f"{family}_{suffix}.csv" for family in base_families])
        columns = ["task", "scenario"]
        if is_fixed:
            columns.append("query_samples")
        columns.extend([quality, metric, "accelerator_type", "benchmark_model"])
        index = {}
        for path in paths:
            rows, empty = read_csv_exact(path, columns)
            validate_common_fields(rows, task=task, scenario=scenario)
            source_notes.append({"task": spec.task, "source": relative_path(path),
                                 "rows": len(rows), "ignored_empty_trailing_columns": empty})
            for row in rows:
                model = row["benchmark_model"]
                if task_key == "detection":
                    model = normalize_detection_model(model)
                device = row["accelerator_type"]
                if device not in spec.devices or model not in spec.models:
                    if is_fixed:
                        raise ValidationError(f"Undeclared fixed-N input: {device}, {model}")
                    continue
                key = (device, model)
                if is_fixed:
                    n = int(row["query_samples"])
                    if n not in N_LEVELS:
                        raise ValidationError(f"Unexpected N={n} in {path}")
                    key = (device, model, n)
                if key in index:
                    raise ValidationError(f"Duplicate {scenario} record: {key}")
                index[key] = row
        measurements[scenario] = index
    return spec, measurements["Single-Stream"], measurements["Multi-Stream"], measurements["Offline"], source_notes


def load_classification():
    return load_fixed_n(CLASSIFICATION_SPEC, "classification", ("mobilenet", "resnet"))


def load_detection():
    return load_fixed_n(DETECTION_SPEC, "detection", ("yolov5", "yolov8", "yolo11"))


def compute_cell(
    spec: DatasetSpec,
    device: str,
    model: str,
    n: int,
    single: dict[str, str] | None,
    multi: dict[str, str] | None,
    offline: dict[str, str] | None,
) -> dict[str, Any]:
    weight = 1.0 / (len(spec.models) * len(N_LEVELS))
    row: dict[str, Any] = {
        "task": spec.task,
        "resolution": spec.resolution,
        "accelerator_type": device,
        "accelerator_label": DEVICE_LABELS[device],
        "benchmark_model": model,
        "model_label": spec.model_labels[model],
        "N": n,
        "point_origin": "measured_fixed_n" if multi else "missing_fixed_n",
        "quality_tolerance_pct": QUALITY_DROP_TOLERANCE_PCT,
        "minimum_quality_pct": MIN_ABSOLUTE_QUALITY_PCT,
        "cell_weight": weight,
        "single_stream_source_file": single.get("_source_file") if single else None,
        "single_stream_source_line": int(single["_source_line"]) if single else None,
        "fixed_n_source_file": multi.get("_source_file") if multi else None,
        "fixed_n_source_line": int(multi["_source_line"]) if multi else None,
        "offline_source_file": offline.get("_source_file") if offline else None,
        "offline_source_line": int(offline["_source_line"]) if offline else None,
    }

    if single is None:
        row.update(status="not_evaluated_missing_single_stream", quality_compatible=None,
                   capped_efficiency=None, s5_contribution=None)
        return row
    if multi is None:
        row.update(status="not_evaluated_missing_fixed_n", quality_compatible=None,
                   capped_efficiency=None, s5_contribution=None)
        return row

    latency = number(single.get("sample_latency_average"))
    throughput_n = number(multi.get("samples_per_second"))
    quality_1 = number(single.get(spec.single_quality_col))
    quality_n = number(multi.get(spec.multi_quality_col))
    throughput_offline = number(offline.get("samples_per_second")) if offline else None
    quality_offline = number(offline.get(spec.offline_quality_col)) if offline else None
    row.update(
        single_stream_latency_ms=latency,
        throughput_n_measured=throughput_n,
        quality_1=quality_1,
        quality_n=quality_n,
        quality_offline=quality_offline,
        throughput_offline=throughput_offline,
    )

    if latency is None or latency <= 0:
        row.update(status="zero_nonpositive_or_nonfinite_single_latency", quality_compatible=False,
                   capped_efficiency=0.0, s5_contribution=0.0)
        return row
    if throughput_n is None or throughput_n <= 0:
        row.update(status="zero_nonpositive_or_nonfinite_fixed_n_throughput", quality_compatible=False,
                   capped_efficiency=0.0, s5_contribution=0.0)
        return row
    if quality_1 is None or quality_1 <= 0 or quality_1 > 100:
        row.update(status="zero_invalid_single_quality", quality_compatible=False,
                   capped_efficiency=0.0, s5_contribution=0.0)
        return row
    if quality_n is None or quality_n < 0 or quality_n > 100:
        row.update(status="zero_invalid_fixed_n_quality", quality_compatible=False,
                   capped_efficiency=0.0, s5_contribution=0.0)
        return row

    quality_drop_pct = (quality_1 - quality_n) / quality_1 * 100.0
    quality_compatible = (
        quality_n >= MIN_ABSOLUTE_QUALITY_PCT
        and quality_within_tolerance(quality_n, quality_1, QUALITY_DROP_TOLERANCE_PCT)
    )
    throughput_1 = 1000.0 / latency
    growth = throughput_n / throughput_1
    efficiency = growth / n
    capped = min(1.0, max(0.0, efficiency)) if quality_compatible else 0.0
    row.update(
        throughput_1_derived=throughput_1,
        growth_g=growth,
        efficiency_e=efficiency,
        quality_drop_pct=quality_drop_pct,
        quality_difference_pp=quality_n - quality_1,
        quality_compatible=quality_compatible,
        capped_efficiency=capped,
        throughput_vs_offline=(
            throughput_n / throughput_offline
            if throughput_offline is not None and throughput_offline > 0 else None
        ),
        status="scored" if quality_compatible else "zero_quality_incompatible",
        s5_contribution=capped * weight,
    )
    return row


def compute_dataset(
    loaded: tuple[
        DatasetSpec,
        dict[tuple[str, str], dict[str, str]],
        dict[tuple[str, str, int], dict[str, str]],
        dict[tuple[str, str], dict[str, str]],
        list[dict[str, Any]],
    ]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    spec, single_map, multi_map, offline_map, source_notes = loaded
    rows: list[dict[str, Any]] = []
    for device in spec.devices:
        for model in spec.models:
            for n in N_LEVELS:
                rows.append(
                    compute_cell(
                        spec, device, model, n,
                        single_map.get((device, model)),
                        multi_map.get((device, model, n)),
                        offline_map.get((device, model)),
                    )
                )
    return rows, source_notes


def summarize_devices(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["task"], row["accelerator_type"])].append(row)
    summaries: list[dict[str, Any]] = []
    for (task, device), values in grouped.items():
        has_ne = any(value["capped_efficiency"] is None for value in values)
        model_names = []
        for value in values:
            if value["model_label"] not in model_names:
                model_names.append(value["model_label"])
        summary: dict[str, Any] = {
            "task": task,
            "accelerator_type": device,
            "accelerator_label": DEVICE_LABELS[device],
            "status": "NE" if has_ne else "scored",
            "model_set": "; ".join(model_names),
            "resolution": values[0]["resolution"],
            "expected_cells": len(values),
            "measured_cells": sum(value["point_origin"] == "measured_fixed_n" for value in values),
            "scored_cells": sum(value["status"] == "scored" for value in values),
            "zero_cells": sum(value["status"].startswith("zero_") for value in values),
            "quality_incompatible_cells": sum(
                value["status"] == "zero_quality_incompatible" for value in values
            ),
            "superlinear_efficiency_cells": sum(
                value.get("efficiency_e") is not None and value["efficiency_e"] > 1.0
                for value in values
            ),
            "s5": None if has_ne else sum(float(value["s5_contribution"]) for value in values),
        }
        for n in N_LEVELS:
            selected = [value for value in values if value["N"] == n]
            summary[f"mean_capped_efficiency_n{n}"] = (
                mean(float(value["capped_efficiency"]) for value in selected)
                if selected and all(value["capped_efficiency"] is not None for value in selected)
                else None
            )
            growth = [float(value["growth_g"]) for value in selected if value.get("growth_g") is not None]
            summary[f"mean_growth_n{n}"] = mean(growth) if growth else None
        offline_values = {
            (value["benchmark_model"], value.get("throughput_offline"))
            for value in values if value.get("throughput_offline") is not None
        }
        offline_numbers = [float(value) for _, value in offline_values]
        summary["mean_offline_throughput"] = mean(offline_numbers) if offline_numbers else None
        summary["median_offline_throughput"] = median(offline_numbers) if offline_numbers else None
        summaries.append(summary)

    order = {
        (CLASSIFICATION_SPEC.task, device): index
        for index, device in enumerate(CLASSIFICATION_SPEC.devices)
    }
    offset = len(CLASSIFICATION_SPEC.devices)
    order.update(
        {(DETECTION_SPEC.task, device): offset + index
         for index, device in enumerate(DETECTION_SPEC.devices)}
    )
    return sorted(summaries, key=lambda item: order[(item["task"], item["accelerator_type"])])


def summarize_models(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["task"], row["accelerator_type"], row["benchmark_model"])].append(row)
    result: list[dict[str, Any]] = []
    for (task, device, model), values in grouped.items():
        item: dict[str, Any] = {
            "task": task,
            "accelerator_type": device,
            "accelerator_label": DEVICE_LABELS[device],
            "benchmark_model": model,
            "model_label": values[0]["model_label"],
            "resolution": values[0]["resolution"],
            "model_s5": (
                mean(float(value["capped_efficiency"]) for value in values)
                if all(value["capped_efficiency"] is not None for value in values) else None
            ),
        }
        for n in N_LEVELS:
            value = next(row for row in values if row["N"] == n)
            item[f"capped_efficiency_n{n}"] = value["capped_efficiency"]
            item[f"growth_n{n}"] = value.get("growth_g")
        result.append(item)
    return result


def build_transition_audit(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["task"], row["accelerator_type"], row["benchmark_model"])].append(row)
    output: list[dict[str, Any]] = []
    for (task, device, model), values in grouped.items():
        ordered = sorted(values, key=lambda item: item["N"])
        if not ordered or ordered[0].get("throughput_1_derived") is None:
            continue
        sequence = [(1, float(ordered[0]["throughput_1_derived"]))]
        sequence.extend(
            (int(value["N"]), float(value["throughput_n_measured"]))
            for value in ordered if value.get("throughput_n_measured") is not None
            and value["throughput_n_measured"] > 0
        )
        for (n0, q0), (n1, q1) in zip(sequence, sequence[1:]):
            relative_change = q1 / q0 - 1.0
            output.append(
                {
                    "task": task,
                    "accelerator_type": device,
                    "benchmark_model": model,
                    "model_label": ordered[0]["model_label"],
                    "from_n": n0,
                    "to_n": n1,
                    "throughput_from": q0,
                    "throughput_to": q1,
                    "relative_change": relative_change,
                    "drop_gt_1pct": relative_change < -0.01,
                }
            )
    return output


def independent_score_recompute(rows: list[dict[str, Any]]) -> dict[tuple[str, str], float | None]:
    """Second-pass score calculation using E fields, not stored contributions."""

    values: dict[tuple[str, str], list[float]] = defaultdict(list)
    unavailable: set[tuple[str, str]] = set()
    for row in rows:
        if row["status"].startswith("not_evaluated_"):
            unavailable.add((row["task"], row["accelerator_type"]))
            values[(row["task"], row["accelerator_type"])].append(0.0)
            continue
        if row["status"] != "scored":
            values[(row["task"], row["accelerator_type"])].append(0.0)
            continue
        q1 = float(row["throughput_1_derived"])
        qn = float(row["throughput_n_measured"])
        n = int(row["N"])
        independent_e = qn / (n * q1)
        independent_cap = min(1.0, max(0.0, independent_e))
        if not math.isclose(
            independent_cap, float(row["capped_efficiency"]),
            rel_tol=FLOAT_TOLERANCE, abs_tol=FLOAT_TOLERANCE,
        ):
            raise ValidationError("Independent cell recomputation differs from primary result")
        values[(row["task"], row["accelerator_type"])].append(independent_cap)
    return {key: None if key in unavailable else sum(items) / len(items) for key, items in values.items()}


CELL_FIELDS = (
    "task", "resolution", "accelerator_type", "accelerator_label", "benchmark_model", "model_label",
    "N", "status", "point_origin", "quality_1", "quality_n", "quality_offline",
    "quality_difference_pp", "quality_drop_pct", "quality_tolerance_pct", "minimum_quality_pct",
    "quality_compatible", "single_stream_latency_ms", "throughput_1_derived", "throughput_n_measured",
    "throughput_offline", "growth_g", "efficiency_e", "capped_efficiency", "throughput_vs_offline",
    "cell_weight", "s5_contribution", "single_stream_source_file", "single_stream_source_line",
    "fixed_n_source_file", "fixed_n_source_line", "offline_source_file", "offline_source_line",
)
DEVICE_FIELDS = (
    "task", "accelerator_type", "accelerator_label", "status", "model_set", "resolution",
    "expected_cells", "measured_cells", "scored_cells", "zero_cells", "quality_incompatible_cells",
    "superlinear_efficiency_cells", "s5",
    "mean_capped_efficiency_n2", "mean_capped_efficiency_n3", "mean_capped_efficiency_n4",
    "mean_capped_efficiency_n8", "mean_growth_n2", "mean_growth_n3", "mean_growth_n4", "mean_growth_n8",
    "mean_offline_throughput", "median_offline_throughput",
)
MODEL_FIELDS = (
    "task", "accelerator_type", "accelerator_label", "benchmark_model", "model_label", "resolution",
    "model_s5", "capped_efficiency_n2", "capped_efficiency_n3", "capped_efficiency_n4",
    "capped_efficiency_n8", "growth_n2", "growth_n3", "growth_n4", "growth_n8",
)
TRANSITION_FIELDS = (
    "task", "accelerator_type", "benchmark_model", "model_label", "from_n", "to_n",
    "throughput_from", "throughput_to", "relative_change", "drop_gt_1pct",
)
def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    class_rows, class_notes = compute_dataset(load_classification())
    detection_rows, detection_notes = compute_dataset(load_detection())
    all_rows = class_rows + detection_rows
    summaries = summarize_devices(all_rows)
    model_summaries = summarize_models(all_rows)
    transitions = build_transition_audit(all_rows)
    independent = independent_score_recompute(all_rows)
    for summary in summaries:
        if summary["status"] != "scored":
            continue
        key = (summary["task"], summary["accelerator_type"])
        if not math.isclose(
            float(summary["s5"]), independent[key],
            rel_tol=FLOAT_TOLERANCE, abs_tol=FLOAT_TOLERANCE,
        ):
            raise ValidationError(f"Independent score mismatch for {key}")

    write_csv(OUTPUT_DIR / "s5_workload_cells.csv", all_rows, CELL_FIELDS)
    write_csv(
        OUTPUT_DIR / "classification_s5_workload.csv",
        [row for row in all_rows if row["task"] == CLASSIFICATION_SPEC.task],
        CELL_FIELDS,
    )
    write_csv(
        OUTPUT_DIR / "detection_s5_workload.csv",
        [row for row in all_rows if row["task"] == DETECTION_SPEC.task],
        CELL_FIELDS,
    )
    write_csv(OUTPUT_DIR / "s5_device_summary.csv", summaries, DEVICE_FIELDS)
    write_csv(OUTPUT_DIR / "s5_model_contributions.csv", model_summaries, MODEL_FIELDS)
    write_csv(OUTPUT_DIR / "throughput_transition_audit.csv", transitions, TRANSITION_FIELDS)
    source_notes = class_notes + detection_notes
    manifest_rows = [
        {
            "task": note["task"],
            "source": note["source"],
            "bytes": (PROJECT_ROOT / note["source"]).stat().st_size,
            "rows": note["rows"],
            "ignored_empty_trailing_columns": note["ignored_empty_trailing_columns"],
            "sha256": sha256(PROJECT_ROOT / note["source"]),
        }
        for note in source_notes
    ]
    write_csv(
        OUTPUT_DIR / "input_manifest.csv", manifest_rows,
        ("task", "source", "bytes", "rows", "ignored_empty_trailing_columns", "sha256"),
    )
    if any(row["status"].startswith("not_evaluated_") for row in all_rows):
        raise ValidationError(
            "Fixed-N records are not evaluated: NE cells and unavailable scores were exported; "
            "complete the declared matrix before generating publication figures"
        )
    print(f"Wrote S5 analysis to {OUTPUT_DIR}")
    for summary in summaries:
        value = "NE" if summary["status"] == "NE" else f"{summary['s5']:.9f}"
        print(f"{summary['task']:16s} | {summary['accelerator_label']:22s} | {value}")


if __name__ == "__main__":
    main()

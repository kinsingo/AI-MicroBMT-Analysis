#!/usr/bin/env python3
"""Reproducibly compute the selective fixed-N concurrency component S6.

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
    S6(d; T) = mean_{t in T, N in {2,3,4,8}} e_hat(d,t,N)

The canonical UDS task-quality rule is applied within the same stack/model:
the fixed-N quality must be at least 15%, and its relative degradation from
the matched N=1 result must not exceed 4%.  An intended missing, non-positive,
non-finite, or quality-incompatible fixed-N cell contributes zero.  A workflow
that was not evaluated (QCS6490 detection) is reported as NE and is not scored.
Offline throughput is joined only to report Q(N)/Q_off; it is never treated as
an N value or used in S6.
"""

from __future__ import annotations

import csv
import hashlib
import math
import os
import platform
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median
from typing import Any, Iterable, Sequence

from .paper_config import load as load_paper_config


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
DATA_ROOT = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "derived" / "concurrency"
FIGURE_DIR = PROJECT_ROOT / "artifacts" / "figures"

PAPER_CONFIG = load_paper_config()
N_LEVELS = tuple(PAPER_CONFIG["classification"]["fixed_n"]["levels"])
QUALITY_DROP_TOLERANCE_PCT = PAPER_CONFIG["feasibility_gate"]["tau_accuracy_drop_pct"]
MIN_ABSOLUTE_QUALITY_PCT = PAPER_CONFIG["feasibility_gate"]["minimum_absolute_quality_pct"]
FLOAT_TOLERANCE = 1e-12

CLASSIFICATION_INPUT_DIR = DATA_ROOT / "classification" / "resolution"
CLASSIFICATION_PATHS = {
    "single": CLASSIFICATION_INPUT_DIR / "single_stream.csv",
    "multi": CLASSIFICATION_INPUT_DIR / "multi_stream.csv",
    "offline": CLASSIFICATION_INPUT_DIR / "offline.csv",
}

DETECTION_DIR = DATA_ROOT / "detection"
DETECTION_MULTI_PATH = DETECTION_DIR / "fixed_n" / "multi_stream.csv"
DETECTION_SINGLE_PATHS = (
    DETECTION_DIR / "base" / "yolov5_single_stream.csv",
    DETECTION_DIR / "base" / "yolov8_single_stream.csv",
    DETECTION_DIR / "base" / "yolo11_single_stream.csv",
)
DETECTION_OFFLINE_PATHS = (
    DETECTION_DIR / "base" / "yolov5_offline.csv",
    DETECTION_DIR / "base" / "yolov8_offline.csv",
    DETECTION_DIR / "base" / "yolo11_offline.csv",
)
DETECTION_BROAD_FOLDERS = (
    "yolov5",
    "yolov7",
    "yolov8",
    "yolov9",
    "yolov10",
    "yolo11",
    "yolo12",
)

CLASSIFICATION_DEVICES = (
    "Apple M4 CPU",
    "Apple M4 ANE",
    "Mobilint-ARIES",
    "DeepX M1",
    "Hailo-8",
    "Qualcomm QCS6490",
    "RTX PRO 6000 Max-Q",
)
DETECTION_DEVICES = (
    "Apple M4 CPU",
    "Apple M4 ANE",
    "Mobilint-ARIES",
    "DeepX M1",
    "Hailo-8",
    "RTX PRO 6000 Max-Q",
)
DETECTION_NE_DEVICES = ("Qualcomm QCS6490",)

DEVICE_LABELS = {
    "Apple M4 CPU": "Apple M4 CPU",
    "Apple M4 ANE": "Apple M4 ANE",
    "Mobilint-ARIES": "Mobilint-ARIES",
    "DeepX M1": "DeepX M1",
    "Hailo-8": "Hailo-8",
    "Qualcomm QCS6490": "Qualcomm QCS6490",
    "RTX PRO 6000 Max-Q": "RTX PRO 6000 Max-Q",
}
SHORT_DEVICE_LABELS = {
    "Apple M4 CPU": "M4 CPU",
    "Apple M4 ANE": "M4 ANE",
    "Mobilint-ARIES": "ARIES",
    "DeepX M1": "DeepX M1",
    "Hailo-8": "Hailo-8",
    "Qualcomm QCS6490": "QCS6490",
    "RTX PRO 6000 Max-Q": "RTX 6000",
}
DEVICE_COLORS = {
    "Apple M4 CPU": (0.004, 0.451, 0.698),
    "Apple M4 ANE": (0.337, 0.706, 0.914),
    "Mobilint-ARIES": (0.008, 0.620, 0.451),
    "DeepX M1": (0.871, 0.561, 0.020),
    "Hailo-8": (0.800, 0.471, 0.737),
    "Qualcomm QCS6490": (0.835, 0.369, 0.000),
    "RTX PRO 6000 Max-Q": (0.435, 0.298, 0.608),
}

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
    return str(path.resolve().relative_to(PROJECT_ROOT.resolve()))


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


def load_classification() -> tuple[
    DatasetSpec,
    dict[tuple[str, str], dict[str, str]],
    dict[tuple[str, str, int], dict[str, str]],
    dict[tuple[str, str], dict[str, str]],
    list[dict[str, Any]],
]:
    single, single_empty = read_csv_exact(
        CLASSIFICATION_PATHS["single"],
        (
            "task", "scenario", "accuracy", "sample_latency_average",
            "accelerator_type", "input_resolution", "benchmark_model",
        ),
    )
    multi, multi_empty = read_csv_exact(
        CLASSIFICATION_PATHS["multi"],
        (
            "task", "scenario", "query_samples", "accuracy", "samples_per_second",
            "accelerator_type", "input_resolution", "benchmark_model",
        ),
    )
    offline, offline_empty = read_csv_exact(
        CLASSIFICATION_PATHS["offline"],
        (
            "task", "scenario", "accuracy", "samples_per_second",
            "accelerator_type", "input_resolution", "benchmark_model",
        ),
    )
    validate_common_fields(single, task="Image Classification", scenario="Single-Stream")
    validate_common_fields(multi, task="Image Classification", scenario="Multi-Stream")
    validate_common_fields(offline, task="Image Classification", scenario="Offline")

    selected_resolution = "inputResolution:224"
    selected_single = [
        row for row in single
        if row["input_resolution"] == selected_resolution
        and row["accelerator_type"] in CLASSIFICATION_SPEC.devices
        and row["benchmark_model"] in CLASSIFICATION_SPEC.models
    ]
    selected_multi = [
        row for row in multi
        if row["input_resolution"] == selected_resolution
        and row["accelerator_type"] in CLASSIFICATION_SPEC.devices
        and row["benchmark_model"] in CLASSIFICATION_SPEC.models
    ]
    selected_offline = [
        row for row in offline
        if row["input_resolution"] == selected_resolution
        and row["accelerator_type"] in CLASSIFICATION_SPEC.devices
        and row["benchmark_model"] in CLASSIFICATION_SPEC.models
    ]
    for row in selected_multi:
        n = number(row["query_samples"])
        if n is None or not n.is_integer() or int(n) not in N_LEVELS:
            raise ValidationError(
                f"Classification Multi-Stream:{row['_source_line']}: unexpected N={row['query_samples']}"
            )
        row["_normalized_n"] = str(int(n))

    single_map = require_unique(
        selected_single, ("accelerator_type", "benchmark_model"), "Classification Single-Stream 224"
    )
    multi_map_raw = require_unique(
        selected_multi,
        ("accelerator_type", "benchmark_model", "_normalized_n"),
        "Classification Multi-Stream 224",
    )
    multi_map = {(d, m, int(n)): row for (d, m, n), row in multi_map_raw.items()}
    offline_map = require_unique(
        selected_offline, ("accelerator_type", "benchmark_model"), "Classification Offline 224"
    )
    source_notes = [
        {
            "task": CLASSIFICATION_SPEC.task,
            "source": relative_path(path),
            "rows": count,
            "ignored_empty_trailing_columns": empty,
        }
        for path, count, empty in (
            (CLASSIFICATION_PATHS["single"], len(single), single_empty),
            (CLASSIFICATION_PATHS["multi"], len(multi), multi_empty),
            (CLASSIFICATION_PATHS["offline"], len(offline), offline_empty),
        )
    ]
    return CLASSIFICATION_SPEC, single_map, multi_map, offline_map, source_notes


def load_detection() -> tuple[
    DatasetSpec,
    dict[tuple[str, str], dict[str, str]],
    dict[tuple[str, str, int], dict[str, str]],
    dict[tuple[str, str], dict[str, str]],
    list[dict[str, Any]],
]:
    single_rows: list[dict[str, str]] = []
    offline_rows: list[dict[str, str]] = []
    source_notes: list[dict[str, Any]] = []
    for path in DETECTION_SINGLE_PATHS:
        rows, empty = read_csv_exact(
            path,
            (
                "task", "scenario", "mAP50", "sample_latency_average",
                "accelerator_type", "benchmark_model",
            ),
        )
        validate_common_fields(rows, task="Object Detection", scenario="Single-Stream")
        single_rows.extend(rows)
        source_notes.append(
            {"task": DETECTION_SPEC.task, "source": relative_path(path), "rows": len(rows),
             "ignored_empty_trailing_columns": empty}
        )
    for path in DETECTION_OFFLINE_PATHS:
        rows, empty = read_csv_exact(
            path,
            (
                "task", "scenario", "mAP50", "samples_per_second",
                "accelerator_type", "benchmark_model",
            ),
        )
        validate_common_fields(rows, task="Object Detection", scenario="Offline")
        offline_rows.extend(rows)
        source_notes.append(
            {"task": DETECTION_SPEC.task, "source": relative_path(path), "rows": len(rows),
             "ignored_empty_trailing_columns": empty}
        )
    multi_rows, multi_empty = read_csv_exact(
        DETECTION_MULTI_PATH,
        (
            "task", "scenario", "query_samples", "mAP_50", "samples_per_second",
            "accelerator_type", "benchmark_model",
        ),
    )
    validate_common_fields(multi_rows, task="Object Detection", scenario="Multi-Stream")
    source_notes.append(
        {"task": DETECTION_SPEC.task, "source": relative_path(DETECTION_MULTI_PATH),
         "rows": len(multi_rows), "ignored_empty_trailing_columns": multi_empty}
    )

    for row in single_rows + offline_rows + multi_rows:
        row["_normalized_model"] = normalize_detection_model(row["benchmark_model"])
    selected_single = [
        row for row in single_rows
        if row["accelerator_type"] in DETECTION_SPEC.devices
        and row["_normalized_model"] in DETECTION_SPEC.models
    ]
    selected_offline = [
        row for row in offline_rows
        if row["accelerator_type"] in DETECTION_SPEC.devices
        and row["_normalized_model"] in DETECTION_SPEC.models
    ]
    selected_multi = [
        row for row in multi_rows
        if row["accelerator_type"] in DETECTION_SPEC.devices
        and row["_normalized_model"] in DETECTION_SPEC.models
    ]
    for row in selected_multi:
        n = number(row["query_samples"])
        if n is None or not n.is_integer() or int(n) not in N_LEVELS:
            raise ValidationError(
                f"Detection Multi-Stream:{row['_source_line']}: unexpected N={row['query_samples']}"
            )
        row["_normalized_n"] = str(int(n))

    single_map = require_unique(
        selected_single, ("accelerator_type", "_normalized_model"), "Detection Single-Stream"
    )
    multi_map_raw = require_unique(
        selected_multi,
        ("accelerator_type", "_normalized_model", "_normalized_n"),
        "Detection Multi-Stream",
    )
    offline_map = require_unique(
        selected_offline, ("accelerator_type", "_normalized_model"), "Detection Offline"
    )
    normalized_single = {(d, m): row for (d, m), row in single_map.items()}
    normalized_multi = {(d, m, int(n)): row for (d, m, n), row in multi_map_raw.items()}
    normalized_offline = {(d, m): row for (d, m), row in offline_map.items()}
    return DETECTION_SPEC, normalized_single, normalized_multi, normalized_offline, source_notes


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
        row.update(status="zero_missing_single_stream", quality_compatible=False,
                   capped_efficiency=0.0, s6_contribution=0.0)
        return row
    if multi is None:
        row.update(status="zero_missing_fixed_n", quality_compatible=False,
                   capped_efficiency=0.0, s6_contribution=0.0)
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
                   capped_efficiency=0.0, s6_contribution=0.0)
        return row
    if throughput_n is None or throughput_n <= 0:
        row.update(status="zero_nonpositive_or_nonfinite_fixed_n_throughput", quality_compatible=False,
                   capped_efficiency=0.0, s6_contribution=0.0)
        return row
    if quality_1 is None or quality_1 <= 0 or quality_1 > 100:
        row.update(status="zero_invalid_single_quality", quality_compatible=False,
                   capped_efficiency=0.0, s6_contribution=0.0)
        return row
    if quality_n is None or quality_n < 0 or quality_n > 100:
        row.update(status="zero_invalid_fixed_n_quality", quality_compatible=False,
                   capped_efficiency=0.0, s6_contribution=0.0)
        return row

    quality_drop_pct = (quality_1 - quality_n) / quality_1 * 100.0
    quality_compatible = (
        quality_n >= MIN_ABSOLUTE_QUALITY_PCT
        and quality_drop_pct <= QUALITY_DROP_TOLERANCE_PCT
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
        s6_contribution=capped * weight,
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
        model_names = []
        for value in values:
            if value["model_label"] not in model_names:
                model_names.append(value["model_label"])
        summary: dict[str, Any] = {
            "task": task,
            "accelerator_type": device,
            "accelerator_label": DEVICE_LABELS[device],
            "status": "scored",
            "model_set": "; ".join(model_names),
            "resolution": values[0]["resolution"],
            "expected_cells": len(values),
            "measured_cells": sum(value["point_origin"] == "measured_fixed_n" for value in values),
            "scored_cells": sum(value["status"] == "scored" for value in values),
            "zero_cells": sum(value["status"] != "scored" for value in values),
            "quality_incompatible_cells": sum(
                value["status"] == "zero_quality_incompatible" for value in values
            ),
            "superlinear_efficiency_cells": sum(
                value.get("efficiency_e") is not None and value["efficiency_e"] > 1.0
                for value in values
            ),
            "s6": sum(float(value["s6_contribution"]) for value in values),
        }
        for n in N_LEVELS:
            selected = [value for value in values if value["N"] == n]
            summary[f"mean_capped_efficiency_n{n}"] = mean(
                float(value["capped_efficiency"]) for value in selected
            )
            summary[f"mean_growth_n{n}"] = mean(
                float(value["growth_g"]) for value in selected if value.get("growth_g") is not None
            )
        offline_values = {
            (value["benchmark_model"], value.get("throughput_offline"))
            for value in values if value.get("throughput_offline") is not None
        }
        offline_numbers = [float(value) for _, value in offline_values]
        summary["mean_offline_throughput"] = mean(offline_numbers) if offline_numbers else None
        summary["median_offline_throughput"] = median(offline_numbers) if offline_numbers else None
        summaries.append(summary)

    detection_models = "; ".join(DETECTION_MODEL_LABELS[name] for name in DETECTION_MODELS)
    for device in DETECTION_NE_DEVICES:
        summaries.append(
            {
                "task": DETECTION_SPEC.task,
                "accelerator_type": device,
                "accelerator_label": DEVICE_LABELS[device],
                "status": "NE",
                "model_set": detection_models,
                "resolution": DETECTION_SPEC.resolution,
                "expected_cells": 0,
                "measured_cells": 0,
                "scored_cells": 0,
                "zero_cells": 0,
                "quality_incompatible_cells": 0,
                "superlinear_efficiency_cells": 0,
                "s6": None,
                **{f"mean_capped_efficiency_n{n}": None for n in N_LEVELS},
                **{f"mean_growth_n{n}": None for n in N_LEVELS},
                "mean_offline_throughput": None,
                "median_offline_throughput": None,
            }
        )
    order = {
        (CLASSIFICATION_SPEC.task, device): index
        for index, device in enumerate(CLASSIFICATION_SPEC.devices)
    }
    offset = len(CLASSIFICATION_SPEC.devices)
    order.update(
        {(DETECTION_SPEC.task, device): offset + index
         for index, device in enumerate(DETECTION_SPEC.devices + DETECTION_NE_DEVICES)}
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
            "model_s6": mean(float(value["capped_efficiency"]) for value in values),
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


def log_normalize(value: float, lower: float, upper: float) -> float:
    """The manuscript Lambda transform, with exact observed caps."""

    if upper <= lower or value <= lower:
        return 0.0
    return min(1.0, math.log(max(value, lower) / lower) / math.log(upper / lower))


def load_detection_broad_suite() -> tuple[
    dict[tuple[str, str], dict[str, str]],
    dict[tuple[str, str], dict[str, str]],
    list[dict[str, Any]],
]:
    """Load the current 20-model detection suite without stale UDS CSVs."""

    single_rows: list[dict[str, str]] = []
    offline_rows: list[dict[str, str]] = []
    notes: list[dict[str, Any]] = []
    for folder in DETECTION_BROAD_FOLDERS:
        single_path = DETECTION_DIR / "base" / f"{folder}_single_stream.csv"
        offline_path = DETECTION_DIR / "base" / f"{folder}_offline.csv"
        single, single_empty = read_csv_exact(
            single_path,
            (
                "task", "scenario", "mAP50", "sample_latency_average",
                "accelerator_type", "benchmark_model",
            ),
        )
        offline, offline_empty = read_csv_exact(
            offline_path,
            (
                "task", "scenario", "mAP50", "samples_per_second",
                "accelerator_type", "benchmark_model",
            ),
        )
        validate_common_fields(single, task="Object Detection", scenario="Single-Stream")
        validate_common_fields(offline, task="Object Detection", scenario="Offline")
        for row in single + offline:
            row["_normalized_model"] = normalize_detection_model(row["benchmark_model"])
        single_rows.extend(single)
        offline_rows.extend(offline)
        notes.extend(
            [
                {
                    "task": "Object Detection broad suite",
                    "source": relative_path(single_path),
                    "rows": len(single),
                    "ignored_empty_trailing_columns": single_empty,
                },
                {
                    "task": "Object Detection broad suite",
                    "source": relative_path(offline_path),
                    "rows": len(offline),
                    "ignored_empty_trailing_columns": offline_empty,
                },
            ]
        )
    selected_devices = ("Apple M4 CPU",) + DETECTION_DEVICES[1:]
    selected_single = [
        row for row in single_rows
        if row["accelerator_type"] in selected_devices
        and row["_normalized_model"] in BROAD_DETECTION_MODELS
    ]
    selected_offline = [
        row for row in offline_rows
        if row["accelerator_type"] in selected_devices
        and row["_normalized_model"] in BROAD_DETECTION_MODELS
    ]
    single_raw = require_unique(
        selected_single, ("accelerator_type", "_normalized_model"), "Detection broad Single-Stream"
    )
    offline_raw = require_unique(
        selected_offline, ("accelerator_type", "_normalized_model"), "Detection broad Offline"
    )
    single_map = {(device, model): row for (device, model), row in single_raw.items()}
    offline_map = {(device, model): row for (device, model), row in offline_raw.items()}
    cpu_models = {
        model for device, model in set(single_map) & set(offline_map)
        if device == "Apple M4 CPU"
    }
    if cpu_models != set(BROAD_DETECTION_MODELS):
        raise ValidationError(
            f"Detection CPU reference is not the intended 20-model set: {sorted(cpu_models)}"
        )
    return single_map, offline_map, notes


def compute_detection_broad_components(
    s6_summaries: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, float]]:
    """Fresh S1/S2/S4/S5 at theta=1, tau=4%, A_min=15%, plus S6."""

    single_map, offline_map, notes = load_detection_broad_suite()
    candidate_devices = DETECTION_DEVICES[1:]  # five non-CPU deployment workflows
    task_rows: list[dict[str, Any]] = []
    for device in candidate_devices:
        for model in BROAD_DETECTION_MODELS:
            single = single_map.get((device, model))
            offline = offline_map.get((device, model))
            cpu_single = single_map.get(("Apple M4 CPU", model))
            cpu_offline = offline_map.get(("Apple M4 CPU", model))
            reasons: list[str] = []
            if single is None:
                reasons.append("missing_single_stream")
            if offline is None:
                reasons.append("missing_offline")
            if cpu_single is None or cpu_offline is None:
                raise ValidationError(f"Missing CPU reference for broad detection model {model}")

            latency = number(single.get("sample_latency_average")) if single else None
            quality_ss = number(single.get("mAP50")) if single else None
            throughput = number(offline.get("samples_per_second")) if offline else None
            quality = number(offline.get("mAP50")) if offline else None
            cpu_latency = number(cpu_single.get("sample_latency_average"))
            cpu_quality = number(cpu_offline.get("mAP50"))
            cpu_throughput = number(cpu_offline.get("samples_per_second"))
            if latency is None or latency <= 0:
                reasons.append("invalid_single_stream_latency")
            if throughput is None or throughput <= 0:
                reasons.append("invalid_offline_throughput")
            if quality is None or quality < 0 or quality > 100:
                reasons.append("invalid_offline_quality")
            if cpu_latency is None or cpu_latency <= 0 or cpu_quality is None or cpu_quality <= 0:
                raise ValidationError(f"Invalid CPU reference for broad detection model {model}")
            if cpu_throughput is None or cpu_throughput <= 0:
                raise ValidationError(f"Invalid CPU Offline throughput for broad detection model {model}")

            speedup = cpu_latency / latency if latency is not None and latency > 0 else None
            quality_drop = (
                (cpu_quality - quality) / cpu_quality * 100.0
                if quality is not None and cpu_quality > 0 else None
            )
            if quality is not None and quality < MIN_ABSOLUTE_QUALITY_PCT:
                reasons.append("quality_below_A_min")
            if quality_drop is not None and quality_drop > QUALITY_DROP_TOLERANCE_PCT:
                reasons.append("quality_drop_above_tau")
            if speedup is not None and speedup < 1.0:
                reasons.append("speedup_below_theta")
            # De-duplicate reasons when a missing record also yielded an invalid field.
            reasons = list(dict.fromkeys(reasons))
            feasible = not reasons
            task_rows.append(
                {
                    "accelerator_type": device,
                    "accelerator_label": DEVICE_LABELS[device],
                    "benchmark_model": model,
                    "single_stream_present": single is not None,
                    "offline_present": offline is not None,
                    "compile_and_run_success": single is not None and offline is not None,
                    "quality_source": "Offline mAP50 (SS cross-check)",
                    "quality_map50": quality,
                    "single_stream_quality_map50": quality_ss,
                    "ss_minus_offline_quality_pp": (
                        quality_ss - quality if quality_ss is not None and quality is not None else None
                    ),
                    "cpu_quality_map50": cpu_quality,
                    "quality_drop_pct": quality_drop,
                    "single_stream_latency_ms": latency,
                    "cpu_single_stream_latency_ms": cpu_latency,
                    "single_stream_speedup": speedup,
                    "offline_throughput": throughput,
                    "cpu_offline_throughput": cpu_throughput,
                    "feasible": feasible,
                    "failure_reasons": ";".join(reasons),
                    "single_stream_source_file": single.get("_source_file") if single else None,
                    "single_stream_source_line": int(single["_source_line"]) if single else None,
                    "offline_source_file": offline.get("_source_file") if offline else None,
                    "offline_source_line": int(offline["_source_line"]) if offline else None,
                    "cpu_single_stream_source_file": cpu_single["_source_file"],
                    "cpu_single_stream_source_line": int(cpu_single["_source_line"]),
                    "cpu_offline_source_file": cpu_offline["_source_file"],
                    "cpu_offline_source_line": int(cpu_offline["_source_line"]),
                }
            )

    feasible_rows = [row for row in task_rows if row["feasible"]]
    s_max = max(float(row["single_stream_speedup"]) for row in feasible_rows)
    gains_by_device: dict[str, list[float]] = {}
    for device in candidate_devices:
        selected = [row for row in task_rows if row["accelerator_type"] == device and row["feasible"]]
        if selected:
            gains_by_device[device] = [
                float(row["offline_throughput"]) / float(row["cpu_offline_throughput"])
                for row in selected
            ]
            assert all(gain > 0.0 and math.isfinite(gain) for gain in gains_by_device[device])
    u_max = max(gain for gains in gains_by_device.values() for gain in gains)
    s6_lookup = {
        row["accelerator_type"]: row["s6"]
        for row in s6_summaries
        if row["task"] == DETECTION_SPEC.task and row["status"] == "scored"
    }
    components: list[dict[str, Any]] = []
    for device in candidate_devices:
        selected = [row for row in task_rows if row["accelerator_type"] == device]
        feasible = [row for row in selected if row["feasible"]]
        if feasible:
            s2 = mean(
                log_normalize(float(row["single_stream_speedup"]), 1.0, s_max)
                for row in feasible
            )
            quality_device = mean(float(row["quality_map50"]) for row in feasible)
            quality_cpu = mean(float(row["cpu_quality_map50"]) for row in feasible)
            average_drop = max(0.0, (quality_cpu - quality_device) / quality_cpu * 100.0)
            s4 = 1.0 - min(1.0, average_drop / QUALITY_DROP_TOLERANCE_PCT)
            workload_gains = gains_by_device[device]
            u_value = mean(workload_gains)
            s5 = mean(log_normalize(gain, 1.0, u_max) for gain in workload_gains)
        else:
            s2 = s4 = s5 = 0.0
            quality_device = quality_cpu = average_drop = None
            u_value = None
        components.append(
            {
                "accelerator_type": device,
                "accelerator_label": DEVICE_LABELS[device],
                "workflow_status": "evaluated",
                "intended_models": len(BROAD_DETECTION_MODELS),
                "feasible_models": len(feasible),
                "S1_coverage": len(feasible) / len(BROAD_DETECTION_MODELS),
                "S2_single_stream_efficiency": s2,
                "S3_resolution_scaling": None,
                "S3_status": "NE (no detection resolution sweep)",
                "S4_quality_retention": s4,
                "S5_offline_throughput_gain": s5,
                "S6_concurrency_efficiency": s6_lookup[device],
                "S6_subset": "YOLOv5u-S; YOLOv8-N/S/M; YOLO11-S",
                "S6_resolution": 640,
                "mean_quality_device_feasible": quality_device,
                "mean_quality_cpu_matched": quality_cpu,
                "average_quality_drop_pct": average_drop,
                "offline_gain_u": u_value,
                "S5_aggregation": "mean transformed per-workload Offline gain",
                "theta": 1.0,
                "tau_acc_pct": QUALITY_DROP_TOLERANCE_PCT,
                "A_min_pct": MIN_ABSOLUTE_QUALITY_PCT,
                "s_max_observed": s_max,
                "u_max_observed": u_max,
            }
        )
    components.append(
        {
            "accelerator_type": "Qualcomm QCS6490",
            "accelerator_label": DEVICE_LABELS["Qualcomm QCS6490"],
            "workflow_status": "NE",
            "intended_models": len(BROAD_DETECTION_MODELS),
            "feasible_models": None,
            "S1_coverage": None,
            "S2_single_stream_efficiency": None,
            "S3_resolution_scaling": None,
            "S3_status": "NE",
            "S4_quality_retention": None,
            "S5_offline_throughput_gain": None,
            "S6_concurrency_efficiency": None,
            "S6_subset": "fixed-N detection workflow not evaluated",
            "S6_resolution": 640,
            "mean_quality_device_feasible": None,
            "mean_quality_cpu_matched": None,
            "average_quality_drop_pct": None,
            "offline_gain_u": None,
            "S5_aggregation": "NE",
            "theta": 1.0,
            "tau_acc_pct": QUALITY_DROP_TOLERANCE_PCT,
            "A_min_pct": MIN_ABSOLUTE_QUALITY_PCT,
            "s_max_observed": s_max,
            "u_max_observed": u_max,
        }
    )
    return task_rows, components, notes, {"s_max": s_max, "u_max": u_max}


def independent_score_recompute(rows: list[dict[str, Any]]) -> dict[tuple[str, str], float]:
    """Second-pass score calculation using E fields, not stored contributions."""

    values: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in rows:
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
    return {key: sum(items) / len(items) for key, items in values.items()}


def pdf_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


class VectorPDF:
    """Tiny dependency-free PDF writer for line/bar plots with vector text."""

    def __init__(self, width: float, height: float) -> None:
        self.width = width
        self.height = height
        self.commands: list[str] = []

    def line(
        self, x0: float, y0: float, x1: float, y1: float,
        color: tuple[float, float, float] = (0, 0, 0), width: float = 0.7,
    ) -> None:
        r, g, b = color
        self.commands.append(
            f"{r:.4f} {g:.4f} {b:.4f} RG {width:.3f} w {x0:.3f} {y0:.3f} m {x1:.3f} {y1:.3f} l S"
        )

    def polyline(
        self, points: Sequence[tuple[float, float]], color: tuple[float, float, float], width: float = 1.2,
    ) -> None:
        if not points:
            return
        r, g, b = color
        path = [f"{points[0][0]:.3f} {points[0][1]:.3f} m"]
        path.extend(f"{x:.3f} {y:.3f} l" for x, y in points[1:])
        self.commands.append(f"{r:.4f} {g:.4f} {b:.4f} RG {width:.3f} w " + " ".join(path) + " S")

    def dashed_line(
        self, x0: float, y0: float, x1: float, y1: float,
        color: tuple[float, float, float] = (0, 0, 0), width: float = 0.7,
    ) -> None:
        r, g, b = color
        self.commands.append(
            f"{r:.4f} {g:.4f} {b:.4f} RG {width:.3f} w [3 2] 0 d "
            f"{x0:.3f} {y0:.3f} m {x1:.3f} {y1:.3f} l S [] 0 d"
        )

    def circle(
        self, x: float, y: float, radius: float, color: tuple[float, float, float]
    ) -> None:
        # Four cubic Beziers, preserving vector output without external packages.
        k = 0.5522847498 * radius
        r, g, b = color
        self.commands.append(
            f"{r:.4f} {g:.4f} {b:.4f} rg {x + radius:.3f} {y:.3f} m "
            f"{x + radius:.3f} {y + k:.3f} {x + k:.3f} {y + radius:.3f} {x:.3f} {y + radius:.3f} c "
            f"{x - k:.3f} {y + radius:.3f} {x - radius:.3f} {y + k:.3f} {x - radius:.3f} {y:.3f} c "
            f"{x - radius:.3f} {y - k:.3f} {x - k:.3f} {y - radius:.3f} {x:.3f} {y - radius:.3f} c "
            f"{x + k:.3f} {y - radius:.3f} {x + radius:.3f} {y - k:.3f} {x + radius:.3f} {y:.3f} c f"
        )

    def diamond(
        self, x: float, y: float, radius: float, color: tuple[float, float, float]
    ) -> None:
        r, g, b = color
        self.commands.append(
            f"{r:.4f} {g:.4f} {b:.4f} rg {x:.3f} {y + radius:.3f} m "
            f"{x + radius:.3f} {y:.3f} l {x:.3f} {y - radius:.3f} l "
            f"{x - radius:.3f} {y:.3f} l h f"
        )

    def rect(
        self, x: float, y: float, width: float, height: float,
        color: tuple[float, float, float], fill: bool = True,
    ) -> None:
        r, g, b = color
        operator = "f" if fill else "S"
        colour_op = "rg" if fill else "RG"
        self.commands.append(
            f"{r:.4f} {g:.4f} {b:.4f} {colour_op} {x:.3f} {y:.3f} {width:.3f} {height:.3f} re {operator}"
        )

    def text(
        self, x: float, y: float, value: str, size: float = 7.0,
        *, bold: bool = False, align: str = "left", color: tuple[float, float, float] = (0, 0, 0),
    ) -> None:
        # Helvetica average width is sufficient for compact plot alignment.
        estimate = len(value) * size * 0.48
        if align == "center":
            x -= estimate / 2
        elif align == "right":
            x -= estimate
        r, g, b = color
        font = "/F2" if bold else "/F1"
        self.commands.append(
            f"BT {r:.4f} {g:.4f} {b:.4f} rg {font} {size:.2f} Tf "
            f"1 0 0 1 {x:.3f} {y:.3f} Tm ({pdf_escape(value)}) Tj ET"
        )

    def write(self, path: Path) -> None:
        stream = ("\n".join(self.commands) + "\n").encode("latin-1", errors="replace")
        objects = [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.width:.3f} {self.height:.3f}] "
                "/Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 6 0 R >>"
            ).encode("ascii"),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
            b"<< /Length " + str(len(stream)).encode("ascii") + b" >>\nstream\n" + stream + b"endstream",
        ]
        data = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets = [0]
        for index, obj in enumerate(objects, start=1):
            offsets.append(len(data))
            data.extend(f"{index} 0 obj\n".encode("ascii"))
            data.extend(obj)
            data.extend(b"\nendobj\n")
        xref = len(data)
        data.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
        data.extend(b"0000000000 65535 f \n")
        for offset in offsets[1:]:
            data.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
        data.extend(
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("ascii")
        )
        path.write_bytes(data)


def plot_efficiency_by_n(summaries: list[dict[str, Any]], path: Path) -> None:
    pdf = VectorPDF(522.0, 300.0)  # 7.25 x 4.17 in
    pdf.rect(0, 0, 522.0, 300.0, (1.0, 1.0, 1.0), True)
    panel_specs = (
        (CLASSIFICATION_SPEC.task, 42.0, "(a) Classification: 3 models at 224 x 224"),
        (DETECTION_SPEC.task, 300.0, "(b) Detection: 5 models at 640 x 640"),
    )
    plot_width, plot_bottom, plot_height = 190.0, 115.0, 145.0
    for task, left, title in panel_specs:
        task_rows = [row for row in summaries if row["task"] == task and row["status"] == "scored"]
        pdf.text(left + plot_width / 2, 278, title, 8.2, bold=True, align="center")
        for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
            y = plot_bottom + tick * plot_height
            pdf.line(left, y, left + plot_width, y, (0.84, 0.84, 0.84), 0.45)
            pdf.text(left - 6, y - 2.2, f"{tick:.2f}", 6.2, align="right", color=(0.25, 0.25, 0.25))
        pdf.line(left, plot_bottom, left, plot_bottom + plot_height, (0.15, 0.15, 0.15), 0.7)
        pdf.line(left, plot_bottom, left + plot_width, plot_bottom, (0.15, 0.15, 0.15), 0.7)
        x_positions = {
            n: left + index * plot_width / (len(N_LEVELS) - 1)
            for index, n in enumerate(N_LEVELS)
        }
        for n, x in x_positions.items():
            pdf.line(x, plot_bottom, x, plot_bottom - 3, (0.15, 0.15, 0.15), 0.6)
            pdf.text(x, plot_bottom - 13, str(n), 6.5, align="center")
        pdf.text(left + plot_width / 2, plot_bottom - 27, "Fixed N", 7.2, align="center")
        pdf.text(left, plot_bottom + plot_height + 7, "Mean capped efficiency", 6.7)
        for row in task_rows:
            device = row["accelerator_type"]
            points = [
                (x_positions[n], plot_bottom + float(row[f"mean_capped_efficiency_n{n}"]) * plot_height)
                for n in N_LEVELS
            ]
            pdf.polyline(points, DEVICE_COLORS[device], 1.25)
            for x, y in points:
                pdf.circle(x, y, 2.0, DEVICE_COLORS[device])
        # Two-column legend below each panel.  S6 is printed so the curve and
        # scalar remain auditable in a single view.
        for index, row in enumerate(task_rows):
            column = index % 2
            line = index // 2
            x = left + column * 98
            y = 67 - line * 13
            device = row["accelerator_type"]
            pdf.line(x, y + 2, x + 12, y + 2, DEVICE_COLORS[device], 1.3)
            pdf.circle(x + 6, y + 2, 1.8, DEVICE_COLORS[device])
            pdf.text(x + 16, y, f"{SHORT_DEVICE_LABELS[device]}  S6={row['s6']:.3f}", 5.8)
        if task == DETECTION_SPEC.task:
            pdf.text(left, 12, "QCS6490: NE (fixed-N workflow not evaluated; not scored)", 5.6, color=(0.25, 0.25, 0.25))
    pdf.write(path)


def plot_s6_bars(summaries: list[dict[str, Any]], path: Path) -> None:
    pdf = VectorPDF(522.0, 266.0)
    pdf.rect(0, 0, 522.0, 266.0, (1.0, 1.0, 1.0), True)
    panel_specs = (
        (CLASSIFICATION_SPEC.task, 26.0, "(a) Classification S6"),
        (DETECTION_SPEC.task, 286.0, "(b) Detection S6"),
    )
    for task, left, title in panel_specs:
        rows = sorted(
            [row for row in summaries if row["task"] == task and row["status"] == "scored"],
            key=lambda item: float(item["s6"]), reverse=True,
        )
        label_width, chart_width = 74.0, 142.0
        chart_left = left + label_width
        pdf.text(left + 111, 245, title, 8.4, bold=True, align="center")
        for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
            x = chart_left + tick * chart_width
            pdf.line(x, 42, x, 226, (0.86, 0.86, 0.86), 0.45)
            pdf.text(x, 30, f"{tick:.2f}", 6.2, align="center")
        bar_height, gap = 16.0, 8.0
        top = 210.0
        for index, row in enumerate(rows):
            y = top - index * (bar_height + gap)
            device = row["accelerator_type"]
            score = float(row["s6"])
            pdf.text(chart_left - 6, y + 4.5, SHORT_DEVICE_LABELS[device], 6.3, align="right")
            pdf.rect(chart_left, y, chart_width * score, bar_height, DEVICE_COLORS[device], True)
            pdf.text(chart_left + chart_width * score + 4, y + 4.5, f"{score:.3f}", 6.2)
        pdf.text(chart_left + chart_width / 2, 14, "S6 (mean capped parallel efficiency)", 6.8, align="center")
        if task == DETECTION_SPEC.task:
            pdf.text(left, 50, "QCS6490: NE", 5.8, color=(0.25, 0.25, 0.25))
    pdf.write(path)


def plot_classification_fixed_n(rows: list[dict[str, Any]], path: Path) -> None:
    """Full-width 224-only 2x3 view: G(N), then raw Q(N)+Offline."""

    selected = [row for row in rows if row["task"] == CLASSIFICATION_SPEC.task]
    if len(selected) != 7 * 3 * 4:
        raise ValidationError("Classification figure source is not the intended 84-cell 224-only matrix")
    pdf = VectorPDF(522.0, 352.0)  # 7.25 x 4.89 in
    pdf.rect(0, 0, 522.0, 352.0, (1.0, 1.0, 1.0), True)
    pdf.text(261, 338, "Classification fixed-N concurrency at 224 x 224", 9.0, bold=True, align="center")
    # Compact common legend in two lines.
    for index, device in enumerate(CLASSIFICATION_DEVICES):
        column = index % 4
        line_index = index // 4
        x = 44 + column * 119
        y = 318 - line_index * 12
        pdf.line(x, y + 2, x + 12, y + 2, DEVICE_COLORS[device], 1.25)
        pdf.circle(x + 6, y + 2, 1.75, DEVICE_COLORS[device])
        pdf.text(x + 16, y, SHORT_DEVICE_LABELS[device], 5.8)

    column_lefts = (36.0, 202.0, 368.0)
    plot_width = 124.0
    top_bottom, top_height = 176.0, 104.0
    raw_bottom, raw_height = 43.0, 104.0
    top_y_max = 8.0
    model_order = CLASSIFICATION_MODELS

    raw_values = []
    for row in selected:
        raw_values.extend(
            value for value in (row.get("throughput_1_derived"), row.get("throughput_n_measured"), row.get("throughput_offline"))
            if value is not None and float(value) > 0
        )
    log_min = math.floor(math.log10(min(float(value) for value in raw_values)))
    log_max = math.ceil(math.log10(max(float(value) for value in raw_values)) )
    if log_max == log_min:
        log_max += 1

    for column_index, (left, model) in enumerate(zip(column_lefts, model_order)):
        pdf.text(
            left + plot_width / 2, 291,
            CLASSIFICATION_MODEL_LABELS[model], 7.8, bold=True, align="center",
        )
        # Top: raw growth G(N), retaining the ideal G=N reference.
        for tick in (0, 2, 4, 6, 8):
            y = top_bottom + tick / top_y_max * top_height
            pdf.line(left, y, left + plot_width, y, (0.86, 0.86, 0.86), 0.4)
            if column_index == 0:
                pdf.text(left - 5, y - 2, str(tick), 5.7, align="right", color=(0.25, 0.25, 0.25))
        pdf.line(left, top_bottom, left, top_bottom + top_height, (0.15, 0.15, 0.15), 0.65)
        pdf.line(left, top_bottom, left + plot_width, top_bottom, (0.15, 0.15, 0.15), 0.65)
        x_for_n = lambda n: left + (n - 1) / 7.0 * plot_width
        pdf.dashed_line(
            x_for_n(1), top_bottom + top_height / top_y_max,
            x_for_n(8), top_bottom + top_height,
            (0.35, 0.35, 0.35), 0.8,
        )
        if column_index == 0:
            pdf.text(left + 4, top_bottom + top_height - 9, "ideal G=N", 5.5, color=(0.3, 0.3, 0.3))
        for n in (1, 2, 3, 4, 8):
            x = x_for_n(n)
            pdf.line(x, top_bottom, x, top_bottom - 2.5, (0.15, 0.15, 0.15), 0.5)
            pdf.text(x, top_bottom - 11, str(n), 5.5, align="center")
        if column_index == 0:
            pdf.text(left, top_bottom + top_height + 4, "Growth G(N)=Q(N)/Q(1)", 5.9)

        # Bottom: raw fixed-N values connected; Offline is a disconnected
        # diamond after a separator to avoid implying an equivalent N.
        for exponent in range(log_min, log_max + 1):
            tick_value = 10 ** exponent
            y = raw_bottom + (exponent - log_min) / (log_max - log_min) * raw_height
            pdf.line(left, y, left + plot_width, y, (0.86, 0.86, 0.86), 0.4)
            if column_index == 0:
                label = f"1e{exponent}" if exponent != 0 else "1"
                pdf.text(left - 5, y - 2, label, 5.6, align="right", color=(0.25, 0.25, 0.25))
        pdf.line(left, raw_bottom, left, raw_bottom + raw_height, (0.15, 0.15, 0.15), 0.65)
        pdf.line(left, raw_bottom, left + plot_width, raw_bottom, (0.15, 0.15, 0.15), 0.65)
        measured_width = plot_width * 0.78
        raw_x_for_n = lambda n: left + (n - 1) / 7.0 * measured_width
        offline_x = left + plot_width * 0.94
        separator_x = left + plot_width * 0.86
        pdf.dashed_line(separator_x, raw_bottom, separator_x, raw_bottom + raw_height, (0.65, 0.65, 0.65), 0.55)
        for n in (1, 2, 3, 4, 8):
            x = raw_x_for_n(n)
            pdf.line(x, raw_bottom, x, raw_bottom - 2.5, (0.15, 0.15, 0.15), 0.5)
            pdf.text(x, raw_bottom - 11, str(n), 5.5, align="center")
        pdf.text(offline_x, raw_bottom - 11, "Off", 5.5, align="center")
        if column_index == 0:
            pdf.text(left, raw_bottom + raw_height + 4, "Aggregate throughput (samples/s, log)", 5.9)

        for device in CLASSIFICATION_DEVICES:
            device_rows = sorted(
                [
                    row for row in selected
                    if row["accelerator_type"] == device and row["benchmark_model"] == model
                ],
                key=lambda row: int(row["N"]),
            )
            if len(device_rows) != len(N_LEVELS):
                raise ValidationError(f"Classification figure source incomplete for {device}, {model}")
            growth_points = [(x_for_n(1), top_bottom + top_height / top_y_max)]
            growth_points.extend(
                (
                    x_for_n(int(row["N"])),
                    top_bottom + min(top_y_max, float(row["growth_g"])) / top_y_max * top_height,
                )
                for row in device_rows
            )
            pdf.polyline(growth_points, DEVICE_COLORS[device], 1.0)
            for x, y in growth_points:
                pdf.circle(x, y, 1.65, DEVICE_COLORS[device])

            q_sequence = [(1, float(device_rows[0]["throughput_1_derived"]))]
            q_sequence.extend((int(row["N"]), float(row["throughput_n_measured"])) for row in device_rows)
            raw_points = [
                (
                    raw_x_for_n(n),
                    raw_bottom + (math.log10(q) - log_min) / (log_max - log_min) * raw_height,
                )
                for n, q in q_sequence
            ]
            pdf.polyline(raw_points, DEVICE_COLORS[device], 1.0)
            for x, y in raw_points:
                pdf.circle(x, y, 1.65, DEVICE_COLORS[device])
            offline_q = float(device_rows[0]["throughput_offline"])
            offline_y = raw_bottom + (math.log10(offline_q) - log_min) / (log_max - log_min) * raw_height
            pdf.diamond(offline_x, offline_y, 2.5, DEVICE_COLORS[device])

    pdf.text(261, 18, "Fixed-N points are measured; N=1 is derived from matched latency. Offline is measured separately and is not an N level.", 6.0, align="center")
    pdf.write(path)


CELL_FIELDS = (
    "task", "resolution", "accelerator_type", "accelerator_label", "benchmark_model", "model_label",
    "N", "status", "point_origin", "quality_1", "quality_n", "quality_offline",
    "quality_difference_pp", "quality_drop_pct", "quality_tolerance_pct", "minimum_quality_pct",
    "quality_compatible", "single_stream_latency_ms", "throughput_1_derived", "throughput_n_measured",
    "throughput_offline", "growth_g", "efficiency_e", "capped_efficiency", "throughput_vs_offline",
    "cell_weight", "s6_contribution", "single_stream_source_file", "single_stream_source_line",
    "fixed_n_source_file", "fixed_n_source_line", "offline_source_file", "offline_source_line",
)
DEVICE_FIELDS = (
    "task", "accelerator_type", "accelerator_label", "status", "model_set", "resolution",
    "expected_cells", "measured_cells", "scored_cells", "zero_cells", "quality_incompatible_cells",
    "superlinear_efficiency_cells", "s6",
    "mean_capped_efficiency_n2", "mean_capped_efficiency_n3", "mean_capped_efficiency_n4",
    "mean_capped_efficiency_n8", "mean_growth_n2", "mean_growth_n3", "mean_growth_n4", "mean_growth_n8",
    "mean_offline_throughput", "median_offline_throughput",
)
MODEL_FIELDS = (
    "task", "accelerator_type", "accelerator_label", "benchmark_model", "model_label", "resolution",
    "model_s6", "capped_efficiency_n2", "capped_efficiency_n3", "capped_efficiency_n4",
    "capped_efficiency_n8", "growth_n2", "growth_n3", "growth_n4", "growth_n8",
)
TRANSITION_FIELDS = (
    "task", "accelerator_type", "benchmark_model", "model_label", "from_n", "to_n",
    "throughput_from", "throughput_to", "relative_change", "drop_gt_1pct",
)
DETECTION_BROAD_TASK_FIELDS = (
    "accelerator_type", "accelerator_label", "benchmark_model", "single_stream_present",
    "offline_present", "compile_and_run_success", "quality_source", "quality_map50",
    "single_stream_quality_map50", "ss_minus_offline_quality_pp", "cpu_quality_map50",
    "quality_drop_pct", "single_stream_latency_ms", "cpu_single_stream_latency_ms",
    "single_stream_speedup", "offline_throughput", "cpu_offline_throughput", "feasible",
    "failure_reasons", "single_stream_source_file", "single_stream_source_line",
    "offline_source_file", "offline_source_line", "cpu_single_stream_source_file",
    "cpu_single_stream_source_line", "cpu_offline_source_file", "cpu_offline_source_line",
)
DETECTION_COMPONENT_FIELDS = (
    "accelerator_type", "accelerator_label", "workflow_status", "intended_models", "feasible_models",
    "S1_coverage", "S2_single_stream_efficiency", "S3_resolution_scaling", "S3_status",
    "S4_quality_retention", "S5_offline_throughput_gain", "S6_concurrency_efficiency",
    "S6_subset", "S6_resolution", "mean_quality_device_feasible", "mean_quality_cpu_matched",
    "average_quality_drop_pct", "offline_gain_u", "S5_aggregation", "theta", "tau_acc_pct", "A_min_pct",
    "s_max_observed", "u_max_observed",
)


def validation_report(
    all_rows: list[dict[str, Any]], summaries: list[dict[str, Any]],
    transitions: list[dict[str, Any]], source_notes: list[dict[str, Any]],
) -> str:
    by_task = defaultdict(list)
    for row in all_rows:
        by_task[row["task"]].append(row)
    score_lookup = {
        (row["task"], row["accelerator_type"]): row["s6"]
        for row in summaries if row["status"] == "scored"
    }
    class_rank = sorted(
        ((device, score_lookup[(CLASSIFICATION_SPEC.task, device)]) for device in CLASSIFICATION_SPEC.devices),
        key=lambda item: float(item[1]), reverse=True,
    )
    detection_rank = sorted(
        ((device, score_lookup[(DETECTION_SPEC.task, device)]) for device in DETECTION_SPEC.devices),
        key=lambda item: float(item[1]), reverse=True,
    )
    class_rows = by_task[CLASSIFICATION_SPEC.task]
    detection_rows = by_task[DETECTION_SPEC.task]
    class_flat = next(
        row for row in summaries
        if row["task"] == CLASSIFICATION_SPEC.task and row["accelerator_type"] == "Apple M4 ANE"
    )
    detection_aries = next(
        row for row in summaries
        if row["task"] == DETECTION_SPEC.task and row["accelerator_type"] == "Mobilint-ARIES"
    )
    classification_offline = sorted(
        (row for row in summaries if row["task"] == CLASSIFICATION_SPEC.task and row["status"] == "scored"),
        key=lambda row: float(row["mean_offline_throughput"]), reverse=True,
    )
    drops = [row for row in transitions if row["drop_gt_1pct"]]
    lines = [
        "# S6 concurrency-score validation report",
        "",
        "## Fixed definition",
        "",
        "- `Q(1)=1000/Single-Stream latency_ms`; Offline is a separate measured endpoint.",
        "- `E(N)=Q(N)/(N Q(1))`; each intended scored cell contributes `min(1,max(0,E(N)))/(models x 4)`.",
        f"- Quality compatibility uses the same stack/model N=1 result: fixed-N quality >= {MIN_ABSOLUTE_QUALITY_PCT:.0f}% and relative degradation <= {QUALITY_DROP_TOLERANCE_PCT:.0f}%.",
        "- Missing, non-finite, non-positive, or quality-incompatible intended measured cells contribute 0. A wholly unevaluated workflow is NE, not 0.",
        "- Classification subset: MobileNetV2, ResNet-50, ResNet-101 at 224x224. The 112x112 and 448x448 results are not used.",
        "- Detection subset: YOLOv5u-S, YOLOv8-N/S/M, YOLO11-S at 640x640. YOLOv8-S is counted once.",
        "",
        "## Input and matrix audit",
        "",
    ]
    for note in source_notes:
        lines.append(
            f"- `{note['source']}`: {note['rows']} data rows; SHA-256 `{sha256(PROJECT_ROOT / note['source'])}`; "
            f"ignored empty trailing columns={note['ignored_empty_trailing_columns']}."
        )
    lines.extend(
        [
            f"- Classification intended matrix: {len(class_rows)} = 7 stacks x 3 models x 4 N levels; measured={sum(row['point_origin']=='measured_fixed_n' for row in class_rows)}.",
            f"- Detection intended matrix: {len(detection_rows)} = 6 stacks x 5 unique models x 4 N levels; measured={sum(row['point_origin']=='measured_fixed_n' for row in detection_rows)}.",
            f"- Zero-scored intended cells: classification={sum(row['status']!='scored' for row in class_rows)}, detection={sum(row['status']!='scored' for row in detection_rows)}.",
            f"- Quality-incompatible cells: classification={sum(row['status']=='zero_quality_incompatible' for row in class_rows)}, detection={sum(row['status']=='zero_quality_incompatible' for row in detection_rows)}.",
            f"- Capped super-linear-efficiency cells: classification={sum((row.get('efficiency_e') or 0)>1 for row in class_rows)}, detection={sum((row.get('efficiency_e') or 0)>1 for row in detection_rows)}.",
            "- Qualcomm QCS6490 detection is NE because the fixed-N workflow was not evaluated; it is absent from the detection average and is not assigned zero.",
            "- Primary contribution sums and an independent direct recomputation agree within 1e-12 for every scored stack.",
            "",
            "## Device scores",
            "",
            "### Classification",
            "",
        ]
    )
    lines.extend(f"- {DEVICE_LABELS[device]}: S6={float(score):.6f}." for device, score in class_rank)
    lines.extend(["", "### Object Detection", ""])
    lines.extend(f"- {DEVICE_LABELS[device]}: S6={float(score):.6f}." for device, score in detection_rank)
    lines.extend(
        [
            "- Qualcomm QCS6490: NE.",
            "",
            "## Manuscript-safe observations",
            "",
            f"- The leading stack changes with the selected task subset: RTX PRO 6000 Max-Q leads classification (S6={float(class_rank[0][1]):.3f}), whereas Mobilint-ARIES leads detection (S6={float(detection_rank[0][1]):.3f}). This is a profile/subset-dependent deployment-stack result, not a universal hardware rank.",
            f"- In classification, Apple M4 CoreML EP has mean growth G(N)={class_flat['mean_growth_n2']:.3f}/{class_flat['mean_growth_n3']:.3f}/{class_flat['mean_growth_n4']:.3f}/{class_flat['mean_growth_n8']:.3f} at N=2/3/4/8, so aggregate throughput is essentially flat while its mean parallel efficiency falls from {class_flat['mean_capped_efficiency_n2']:.3f} to {class_flat['mean_capped_efficiency_n8']:.3f}.",
            f"- Detection Mobilint-ARIES retains the highest mean N=8 efficiency ({detection_aries['mean_capped_efficiency_n8']:.3f}); its mean G(8) is {detection_aries['mean_growth_n8']:.3f}, illustrating a different fixed-N response from the classification CoreML endpoint.",
            f"- High Offline throughput does not imply high S6 in the controlled classification subset: {DEVICE_LABELS[classification_offline[0]['accelerator_type']]} has the largest mean Offline throughput ({classification_offline[0]['mean_offline_throughput']:.1f} samples/s) but S6={classification_offline[0]['s6']:.3f}, below RTX PRO 6000 Max-Q at S6={score_lookup[(CLASSIFICATION_SPEC.task, 'RTX PRO 6000 Max-Q')]:.3f}.",
            f"- Adjacent aggregate-throughput decreases greater than 1% occur in {sum(row['task']==CLASSIFICATION_SPEC.task for row in drops)} classification transitions and {sum(row['task']==DETECTION_SPEC.task for row in drops)} detection transitions. These are measured stack-model associations; the compact exports do not identify a low-level cause.",
            "- Scores from the two task subsets must be labeled with their model set and resolution. They should not be read as the same workload-independent quantity.",
            "",
            "## Output audit",
            "",
            "- `s6_workload_cells.csv` contains every intended cell, raw joins, quality decision, E(N), cap, weight, and contribution.",
            "- `classification_s6_workload.csv` and `detection_s6_workload.csv` are task-specific views of the same rows.",
            "- `s6_device_summary.csv` contains device S6 and per-N means; `s6_model_contributions.csv` retains model-level decomposition.",
            "- `throughput_transition_audit.csv` reports every adjacent 1->2->3->4->8 transition and flags drops over 1%.",
            "- `classification_fixed_n_224.pdf` is the manuscript-oriented 2x3 view (top: G(N); bottom: raw Q(N) with a disconnected Offline endpoint).",
            "- `s6_mean_efficiency_by_n.pdf` and `s6_device_scores.pdf` are dependency-free vector summary PDFs generated from `s6_device_summary.csv` values.",
            "- No raw input CSV or Overleaf project is written by this script.",
            "",
            "## Reproduction environment",
            "",
            f"- Python: `{platform.python_version()}`; platform: `{platform.platform()}`.",
            f"- Script: `{relative_path(Path(__file__))}`; SHA-256 `{sha256(Path(__file__))}`.",
        ]
    )
    return "\n".join(lines) + "\n"


def detection_broad_report(
    task_rows: list[dict[str, Any]], components: list[dict[str, Any]],
    notes: list[dict[str, Any]],
) -> str:
    evaluated = [row for row in components if row["workflow_status"] == "evaluated"]
    max_quality_difference = max(
        abs(float(row["ss_minus_offline_quality_pp"]))
        for row in task_rows if row["ss_minus_offline_quality_pp"] is not None
    )
    lines = [
        "# Fresh detection broad-suite S1--S6 audit",
        "",
        "This table is recomputed from the current raw Single-Stream and Offline CSVs; no prior detection UDS summary is read.",
        "",
        "## Fixed gate and formulas",
        "",
        "- Intended base suite: 20 unique YOLO models at the fixed 640x640 detection input.",
        "- Gate: both Single-Stream and Offline records present, Offline mAP50 >= 15%, CPU-relative mAP50 degradation <= 4%, and Single-Stream speedup over Apple M4 CPU >= 1.",
        "- Offline mAP50 is the task-quality value, matching the existing UDS implementation; Single-Stream mAP50 is retained as a cross-check.",
        f"- SS/Offline mAP50 agreement: maximum absolute difference {max_quality_difference:.6f} percentage point across observed rows.",
        "- S1/S2/S4/S5 follow the manuscript Lambda/feasible-set definitions. The observed caps are recomputed over the five evaluated non-CPU workflows.",
        "- S3 is NE because this detection dataset has no resolution sweep. S6 uses the separate five-model fixed-N subset; its subset and resolution are written with the score.",
        "- Missing intended Hailo-8 YOLO12 rows are coverage failures, not removed from the S1 denominator. QCS6490 is a wholly unevaluated detection workflow and remains NE.",
        "",
        "## Fresh component values",
        "",
        "| Deployment stack | Feasible | S1 | S2 | S3 | S4 | S5 | S6 |",
        "|---|---:|---:|---:|:---:|---:|---:|---:|",
    ]
    for row in evaluated:
        lines.append(
            f"| {row['accelerator_label']} | {row['feasible_models']}/20 | "
            f"{row['S1_coverage']:.6f} | {row['S2_single_stream_efficiency']:.6f} | NE | "
            f"{row['S4_quality_retention']:.6f} | {row['S5_offline_throughput_gain']:.6f} | "
            f"{row['S6_concurrency_efficiency']:.6f} |"
        )
    lines.append("| Qualcomm QCS6490 | NE | NE | NE | NE | NE | NE | NE |")
    lines.extend(["", "## Gate failures", ""])
    for device in DETECTION_DEVICES[1:]:
        failed = [
            row for row in task_rows
            if row["accelerator_type"] == device and not row["feasible"]
        ]
        if not failed:
            lines.append(f"- {DEVICE_LABELS[device]}: none (20/20 feasible).")
        else:
            detail = ", ".join(
                f"{row['benchmark_model']} [{row['failure_reasons']}]" for row in failed
            )
            lines.append(f"- {DEVICE_LABELS[device]}: {detail}.")
    lines.extend(["", "## Input hashes", ""])
    for note in notes:
        path = PROJECT_ROOT / note["source"]
        lines.append(f"- `{note['source']}`: SHA-256 `{sha256(path)}`.")
    lines.extend(
        [
            "",
            "## Traceability",
            "",
            "- `detection_broad_uds_task_audit.csv` records every device/model gate input, decision, reason, and source line.",
            "- `detection_s1_s6_components.csv` is the manuscript-table source.",
            "- `detection_broad_input_manifest.csv` pins all 14 raw inputs.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    class_rows, class_notes = compute_dataset(load_classification())
    detection_rows, detection_notes = compute_dataset(load_detection())
    all_rows = class_rows + detection_rows
    summaries = summarize_devices(all_rows)
    model_summaries = summarize_models(all_rows)
    transitions = build_transition_audit(all_rows)
    detection_broad_tasks, detection_components, detection_broad_notes, _ = (
        compute_detection_broad_components(summaries)
    )

    independent = independent_score_recompute(all_rows)
    for summary in summaries:
        if summary["status"] != "scored":
            continue
        key = (summary["task"], summary["accelerator_type"])
        if not math.isclose(
            float(summary["s6"]), independent[key],
            rel_tol=FLOAT_TOLERANCE, abs_tol=FLOAT_TOLERANCE,
        ):
            raise ValidationError(f"Independent score mismatch for {key}")

    write_csv(OUTPUT_DIR / "s6_workload_cells.csv", all_rows, CELL_FIELDS)
    write_csv(
        OUTPUT_DIR / "classification_s6_workload.csv",
        [row for row in all_rows if row["task"] == CLASSIFICATION_SPEC.task],
        CELL_FIELDS,
    )
    write_csv(
        OUTPUT_DIR / "detection_s6_workload.csv",
        [row for row in all_rows if row["task"] == DETECTION_SPEC.task],
        CELL_FIELDS,
    )
    write_csv(OUTPUT_DIR / "s6_device_summary.csv", summaries, DEVICE_FIELDS)
    write_csv(OUTPUT_DIR / "s6_model_contributions.csv", model_summaries, MODEL_FIELDS)
    write_csv(OUTPUT_DIR / "throughput_transition_audit.csv", transitions, TRANSITION_FIELDS)
    write_csv(
        OUTPUT_DIR / "detection_broad_uds_task_audit.csv",
        detection_broad_tasks,
        DETECTION_BROAD_TASK_FIELDS,
    )
    write_csv(
        OUTPUT_DIR / "detection_s1_s6_components.csv",
        detection_components,
        DETECTION_COMPONENT_FIELDS,
    )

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
    broad_manifest_rows = [
        {
            "task": note["task"],
            "source": note["source"],
            "bytes": (PROJECT_ROOT / note["source"]).stat().st_size,
            "rows": note["rows"],
            "ignored_empty_trailing_columns": note["ignored_empty_trailing_columns"],
            "sha256": sha256(PROJECT_ROOT / note["source"]),
        }
        for note in detection_broad_notes
    ]
    write_csv(
        OUTPUT_DIR / "detection_broad_input_manifest.csv", broad_manifest_rows,
        ("task", "source", "bytes", "rows", "ignored_empty_trailing_columns", "sha256"),
    )
    plot_efficiency_by_n(summaries, OUTPUT_DIR / "s6_mean_efficiency_by_n.pdf")
    plot_s6_bars(summaries, OUTPUT_DIR / "s6_device_scores.pdf")
    # Keep the stdlib PDF as an audit diagnostic.  The publication renderer
    # writes the exact manuscript-style Figure in a separate pipeline step.
    plot_classification_fixed_n(all_rows, OUTPUT_DIR / "classification_fixed_n_224_diagnostic.pdf")
    report = validation_report(all_rows, summaries, transitions, source_notes)
    (OUTPUT_DIR / "validation_report.md").write_text(report, encoding="utf-8")
    (OUTPUT_DIR / "detection_broad_validation.md").write_text(
        detection_broad_report(detection_broad_tasks, detection_components, detection_broad_notes),
        encoding="utf-8",
    )

    print(f"Wrote S6 analysis to {OUTPUT_DIR}")
    for summary in summaries:
        value = "NE" if summary["status"] == "NE" else f"{summary['s6']:.9f}"
        print(f"{summary['task']:16s} | {summary['accelerator_label']:22s} | {value}")


if __name__ == "__main__":
    main()

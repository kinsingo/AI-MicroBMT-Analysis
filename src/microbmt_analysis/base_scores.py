"""Build matched base-workload metrics without changing benchmark result CSVs."""
from __future__ import annotations
from collections import Counter
from decimal import Decimal
import csv
import math
from pathlib import Path
from .paper_config import load

ROOT = Path(__file__).resolve().parents[2]
CPU = load()["cpu_reference"]

def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))

def number(value: object) -> float | None:
    try:
        result = float(value)
    except (ValueError, TypeError):
        return None
    return result if math.isfinite(result) else None

def positive(value: object) -> float | None:
    result = number(value)
    return result if result is not None and result > 0 else None

def write_rows(path: Path, rows: list[dict], columns: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns or list(rows[0]))
        writer.writeheader()
        writer.writerows([{k: "" if v is None else v for k, v in r.items()} for r in rows])

def normalize_detection_model(value: str) -> str:
    suffixes = ("_opset12_bgr2rgb_normalized_quantized_model_compiled", "_bgr2rgb_normalized_quantized_model_compiled", "_dynamic_batch_opset12", "_dynamic_batch", "_opset12", "_opset13", "_opset14")
    while True:
        for suffix in suffixes:
            if value.endswith(suffix):
                value = value[:-len(suffix)]
                break
        else:
            return value

def load_base_sources(root: Path, task_key: str = "classification") -> tuple[dict, dict]:
    """Index each scenario by (device, workload), rejecting duplicates."""
    indices = []
    for suffix in ("single_stream", "offline"):
        indexed = {}
        for path in sorted((root / "data" / task_key / "base").glob(f"*_{suffix}.csv")):
            for row in read_rows(path):
                if task_key == "detection":
                    row["benchmark_model"] = normalize_detection_model(row["benchmark_model"])
                    row["accuracy"] = row["mAP50"]
                key = (row["accelerator_type"], row["benchmark_model"])
                if key in indexed:
                    raise ValueError(f"Duplicate base {suffix} measurement: {key}")
                indexed[key] = row
        if not indexed:
            raise ValueError(f"No {suffix} input results")
        indices.append(indexed)
    return tuple(indices)

def quality_within_tolerance(quality, reference, max_drop_pct):
    """Compare the reported decimal percentages at the inclusive decision boundary."""
    q, ref, drop = (Decimal(str(value)) for value in (quality, reference, max_drop_pct))
    return 100 * q >= ref * (100 - drop)


def gate_case(quality, latency, ref_quality, ref_latency, gate):
    """Classify before rounding, testing absolute failure, quality, then latency."""
    if quality is None or latency is None or quality < gate["minimum_absolute_quality_pct"]:
        return "C4"
    if not quality_within_tolerance(quality, ref_quality, gate["tau_accuracy_drop_pct"]):
        return "C3"
    if Decimal(str(latency)) * Decimal(str(gate["theta_speedup"])) > Decimal(str(ref_latency)):
        return "C2"
    return "C1"


def build_detailed_base(root: Path = ROOT, task_key: str = "classification", gate=None) -> list[dict]:
    config = load()
    single, offline = load_base_sources(root, task_key)
    models = sorted(model for device, model in single if device == CPU)
    expected = config[task_key]["intended_base_models"]
    if len(models) != expected:
        raise ValueError(f"CPU base suite has {len(models)} models; expected {expected}")
    devices = config["uds"]["cohort_devices"] if task_key == "classification" else config["detection"]["cohort_devices"]
    allowed_single = {CPU, *devices, *(config["host_cpus"][d] for d in devices)}
    if any(d not in allowed_single or m not in models for d, m in single):
        raise ValueError("Undeclared Single-Stream device or model")
    if any(d not in {CPU, *devices} or m not in models for d, m in offline):
        raise ValueError("Undeclared Offline device or model")
    gate = gate or config["feasibility_gate"]
    rows = []
    for device in devices:
        host = config["host_cpus"][device]
        for model in models:
            ss = single.get((device, model), {})
            off = offline.get((device, model), {})
            cpu_ss = single[CPU, model]
            cpu_off = offline[CPU, model]
            host_ss = single[host, model]
            quality = number(ss.get("accuracy"))
            latency = positive(ss.get("sample_latency_average"))
            quality_cpu = positive(cpu_ss["accuracy"])
            latency_cpu = positive(cpu_ss["sample_latency_average"])
            quality_host = positive(host_ss["accuracy"])
            latency_host = positive(host_ss["sample_latency_average"])
            if None in (quality_cpu, latency_cpu, quality_host, latency_host):
                raise ValueError(f"Invalid CPU reference for {device}, {model}")
            case = gate_case(quality, latency, quality_cpu, latency_cpu, gate)
            host_case = gate_case(quality, latency, quality_host, latency_host, gate)
            reason = {"C1": "passed", "C2": "single_stream_latency", "C3": "relative_quality_loss",
                      "C4": "absent_result" if not ss else "absolute_quality_or_invalid_measurement"}[case]
            rows.append({
                "task": "Image Classification" if task_key == "classification" else "Object Detection",
                "device": device, "benchmark_model": model, "resolution": config[task_key]["base_resolution"],
                "accuracy": quality, "accuracy_cpu": quality_cpu,
                "accuracy_drop": 100 * (quality_cpu - quality) / quality_cpu if quality is not None else None,
                "latency_singlestream": latency, "latency_cpu": latency_cpu,
                "speedup": latency_cpu / latency if latency else None,
                "throughput_offline": positive(off.get("samples_per_second")),
                "throughput_cpu": positive(cpu_off.get("samples_per_second")),
                "case": case, "feasible": int(case == "C1"), "reason": reason,
                "host_cpu": host, "host_accuracy": quality_host, "host_latency": latency_host,
                "host_case": host_case,
            })
    return rows


def main() -> None:
    folder = ROOT / "artifacts/revision/base_scores"
    counts = []
    for key in ("classification", "detection"):
        rows = build_detailed_base(ROOT, key)
        write_rows(folder / ("detailed_base.csv" if key == "classification" else "detection_detailed_base.csv"), rows)
        for device in dict.fromkeys(r["device"] for r in rows):
            group = [r for r in rows if r["device"] == device]
            common = Counter(r["case"] for r in group)
            host = Counter(r["host_case"] for r in group)
            n = len(group)
            counts.append({"Task": key, "Device": device, "Suite": n,
                           **{f"Common_C{i}": common[f"C{i}"] for i in range(1,5)},
                           **{f"Host_C{i}": host[f"C{i}"] for i in range(1,5)},
                           "Common_S1": common["C1"]/n, "Host_S1": host["C1"]/n,
                           "Delta_pp": 100*(host["C1"]-common["C1"])/n})
    write_rows(folder / "host_cpu_feasibility.csv", counts)


if __name__ == "__main__":
    main()

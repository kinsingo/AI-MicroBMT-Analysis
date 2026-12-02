"""Compute six-component UDS on common and conditional workload supports."""
from __future__ import annotations
import math
from copy import deepcopy
from pathlib import Path
from statistics import mean
from .paper_config import load
from .base_scores import ROOT, build_detailed_base, load_base_sources, normalize_detection_model, number, positive, quality_within_tolerance, read_rows, write_rows

COMPONENTS = tuple(f"S{i}" for i in range(1, 7))
OUTPUT = ROOT / "artifacts/revision/uds"
EPSILON = 1e-6


def log_minmax(value: float, lower: float, upper: float) -> float:
    """Bounded logarithmic score, including valid degenerate no-gain bounds."""
    if lower <= 0 or upper <= lower or value <= lower:
        return 0.0
    if value >= upper:
        return 1.0
    return math.log(value / lower) / math.log(upper / lower)


def quality_retention(rows: list[dict], tolerance: float) -> float | None:
    """Ratio of mean matched qualities, preserving the established estimator."""
    if not rows:
        return None
    cpu_mean = mean(row["accuracy_cpu"] for row in rows)
    if cpu_mean <= 0:
        return None
    drop = 100 * max(0.0, (cpu_mean - mean(row["accuracy"] for row in rows)) / cpu_mean)
    return max(0.0, 1.0 - min(1.0, drop / tolerance))


def workload_supports(rows: list[dict], devices: list[str]) -> dict:
    indexed = {}
    for row in rows:
        key = (row["device"], row["benchmark_model"])
        if key in indexed:
            raise ValueError(f"Duplicate detailed workload: {key}")
        indexed[key] = row
    feasible = {d: {m for (dev, m), r in indexed.items() if dev == d and r["feasible"]} for d in devices}
    common = set.intersection(*(feasible[d] for d in devices)) if devices else set()
    offline = {m for m in common if all(positive(indexed[d, m]["throughput_offline"]) and positive(indexed[d, m]["throughput_cpu"]) for d in devices)}
    conditional_offline = {
        d: {m for m in feasible[d] if positive(indexed[d, m]["throughput_offline"]) and positive(indexed[d, m]["throughput_cpu"])}
        for d in devices
    }
    return {"index": indexed, "feasible": feasible, "common": common, "offline": offline, "conditional_offline": conditional_offline}


def load_peak_metadata(root: Path, devices: list[str]) -> tuple[dict, list[dict]]:
    """Use one vendor-reported peak per accelerator, preserving its stated conditions."""
    indexed = {r["device"]: r for r in read_rows(root / "data/metadata/hardware.csv")}
    peaks, audit = {}, []
    for device in devices:
        row = indexed.get(device, {})
        value = positive(row.get("reported_peak_tops")) if row.get("source_url") else None
        peaks[device] = value
        audit.append({"Device": device, "VendorPeakTOPS": value,
                      "ReportedPrecision": row.get("reported_peak_precision"), "Sparsity": row.get("sparsity"),
                      "Source": row.get("source_reference"), "SourceURL": row.get("source_url")})
    return peaks, audit


def fixed_n_scores(root: Path, devices: list[str], models: set[str], levels: list[int], gate: dict, task_key: str = "classification") -> tuple[dict, list[dict]]:
    folder = root / "data" / task_key / "fixed_n"
    single, _ = load_base_sources(root, task_key)
    raw_multi = read_rows(folder / "multi_stream.csv")
    multi = {}
    for row in raw_multi:
        if task_key == "detection":
            row["benchmark_model"] = normalize_detection_model(row["benchmark_model"])
            row["accuracy"] = row["mAP_50"]
        key = (row["accelerator_type"], row["benchmark_model"], int(row["query_samples"]))
        if key in multi:
            raise ValueError(f"Duplicate fixed-N cell: {key}")
        multi[key] = row
    return score_fixed_n_cells(single, multi, devices, models, levels, gate, 224 if task_key == "classification" else 640)


def score_fixed_n_cells(single: dict, multi: dict, devices: list[str], models: set[str], levels: list[int], gate: dict, resolution: int = 224) -> tuple[dict, list[dict]]:
    """Failures contribute zero; NE is explicit and never silently changes support."""
    scores, contributions = {}, []
    for device in devices:
        values = []
        has_ne = False
        for model in sorted(models):
            baseline = single.get((device, model))
            for n in levels:
                row = multi.get((device, model, n))
                status, raw, capped, drop = "valid", None, None, None
                latency = positive(baseline.get("sample_latency_average")) if baseline else None
                q1 = 1000 / latency if latency else None
                a1 = positive(baseline.get("accuracy")) if baseline else None
                qn = positive(row.get("samples_per_second")) if row else None
                an = number(row.get("accuracy")) if row else None
                if baseline is None or row is None:
                    status = "not_evaluated"
                    has_ne = True
                elif not q1 or not a1 or a1 > 100 or not qn or an is None or not 0 <= an <= 100:
                    status = "evaluation_failed"
                    capped = 0.0
                else:
                    drop = 100 * (a1 - an) / a1
                    raw = qn / (n * q1)
                    if an < gate["minimum_absolute_quality_pct"]:
                        status = "below_minimum_quality"
                    elif not quality_within_tolerance(an, a1, gate["tau_accuracy_drop_pct"]):
                        status = "quality_incompatible"
                    capped = min(1.0, raw) if status == "valid" else 0.0
                if capped is not None:
                    values.append(capped)
                contributions.append({"Device": device, "Model": model, "Resolution": resolution, "N": n,
                                      "Throughput_1": q1, "Throughput_N": qn,
                                      "Quality_1": a1, "Quality_N": an, "QualityDropPct": drop,
                                      "RawEfficiency": raw, "CappedEfficiency": capped, "Status": status})
        intended = len(models) * len(levels)
        scores[device] = sum(values) / intended if intended and not has_ne else None
    return scores, contributions


def normalization_bounds(supports: dict, devices: list[str], peaks: dict, theta: float, policy: str) -> dict:
    indexed = supports["index"]
    performance = {d: supports["common"] if policy == "common" else supports["feasible"][d] for d in devices}
    offline = {d: supports["offline"] if policy == "common" else supports["conditional_offline"][d] for d in devices}
    speeds = [indexed[d, m]["speedup"] for d in devices for m in performance[d]]
    gains = [indexed[d, m]["throughput_offline"] / indexed[d, m]["throughput_cpu"] for d in devices for m in offline[d]]
    peak_values = {}
    for d in devices:
        peak = positive(peaks.get(d))
        if peak and offline[d]:
            peak_values[d] = mean(indexed[d, m]["throughput_offline"] for m in offline[d]) / peak
    peak_max = max(peak_values.values()) if peak_values and len(peak_values) == len(devices) else None
    return {
        "S2": (theta, max(speeds) + EPSILON if speeds else None),
        "S4": (1.0, max(gains) if gains else None),
        "S6": (0.0, peak_max),
        "peak_leaders": "|".join(d for d in devices if d in peak_values and peak_values[d] == peak_max),
        "peak_values": peak_values,
        "performance": performance,
        "offline": offline,
    }


def aggregate_components(rows: list[dict], config: dict, peaks: dict, fixed_common: dict, fixed_conditional: dict) -> tuple[list[dict], list[dict], list[dict]]:
    devices = config["uds"]["cohort_devices"]
    gate = config["feasibility_gate"]
    supports = workload_supports(rows, devices)
    bounds = {p: normalization_bounds(supports, devices, peaks, gate["theta_speedup"], p) for p in ("common", "conditional")}
    indexed = supports["index"]
    fixed_models = set(config["classification"]["fixed_n"]["models"])
    common_fixed = supports["common"] & fixed_models
    suite_count = config["classification"]["intended_base_models"]
    outputs = []
    for population, policy in (("common", "common"), ("conditional", "common"), ("conditional", "conditional")):
        selected_bounds = bounds[policy]
        for device in devices:
            model_set = supports["common"] if population == "common" else supports["feasible"][device]
            q_set = supports["offline"] if population == "common" else supports["conditional_offline"][device]
            selected = [indexed[device, m] for m in sorted(model_set)]
            selected_q = [indexed[device, m] for m in sorted(q_set)]
            s2lo, s2hi = selected_bounds["S2"]
            s4lo, s4hi = selected_bounds["S4"]
            peak_reference = selected_bounds["S6"][1]
            mean_q = mean(r["throughput_offline"] for r in selected_q) if selected_q else None
            device_peak = positive(peaks.get(device))
            peak_value = mean_q / device_peak if mean_q and device_peak else None
            peak_ratio = peak_value / peak_reference if peak_value is not None and peak_reference else None
            s6 = peak_ratio
            if population == "conditional" and policy == "common" and peak_ratio is not None:
                s6 = min(1.0, peak_ratio)
            components = [
                len(supports["feasible"][device]) / suite_count,
                mean(log_minmax(r["speedup"], s2lo, s2hi) for r in selected) if selected and s2hi is not None else None,
                quality_retention(selected, gate["tau_accuracy_drop_pct"]),
                mean(log_minmax(r["throughput_offline"] / r["throughput_cpu"], s4lo, s4hi) for r in selected_q) if selected_q and s4hi is not None else None,
                (fixed_common if population == "common" else fixed_conditional).get(device),
                s6,
            ]
            for value in components:
                if value is not None and not (math.isfinite(value) and 0 <= value <= 1 + 1e-12):
                    raise ValueError(f"Invalid component: {device}, {components}")
            models_n = len(common_fixed if population == "common" else fixed_models)
            outputs.append({"Population": population, "BoundsPolicy": policy, "Device": device,
                            "FeasibleCount": len(supports["feasible"][device]), "SuiteCount": suite_count,
                            "PerformanceCount": len(model_set), "OfflineCount": len(q_set),
                            "FixedNModelCount": models_n, "FixedNCellCount": models_n * len(config["classification"]["fixed_n"]["levels"]),
                            "MeanOfflineSamplesPerSecond": mean_q, "VendorPeakTOPS": device_peak,
                            "SamplesPerSecondPerTOPS": peak_value, "S6Reference": peak_reference,
                            "S6ReferenceDevice": selected_bounds["peak_leaders"], "S6RawRatio": peak_ratio,
                            "S6ExceededReference": int(peak_ratio > 1) if peak_ratio is not None else None,
                            **dict(zip(COMPONENTS, components)),
                            "Status": "scored" if None not in components else "not_evaluated"})
    bounds_rows = []
    metadata_status = "complete" if all(positive(peaks.get(d)) for d in devices) else "incomplete_peak_metadata"
    for policy, bound in bounds.items():
        for component in ("S2", "S4", "S6"):
            lower, upper = bound[component]
            count = (sum(len(bound["performance"][d]) for d in devices) if component == "S2" else
                     sum(len(bound["offline"][d]) for d in devices) if component == "S4" else len(bound["peak_values"]))
            bounds_rows.append({"BoundsPolicy": policy, "Component": component, "Lower": lower, "Upper": upper,
                                "SupportCount": count, "MetadataStatus": metadata_status if component == "S6" else "not_applicable"})
    membership = []
    for row in rows:
        model = row["benchmark_model"]
        if not row["feasible"]:
            reason = row["reason"]
        elif model not in supports["common"]:
            reason = "not_gate_feasible_in_all_stacks"
        elif model not in supports["offline"]:
            reason = "offline_missing_in_at_least_one_stack_or_cpu"
        else:
            reason = "included"
        membership.append({"Task": row["task"], "WorkloadID": f'{row["task"]}|{model}|{row["resolution"]}',
                           "Model": model, "Resolution": row["resolution"], "Device": row["device"],
                           "GatePassed": row["feasible"], "InCommon": int(model in supports["common"]),
                           "InOfflineSupport": int(model in supports["offline"]),
                           "InFixedNSupport": int(model in common_fixed), "Reason": reason})
    return outputs, bounds_rows, membership


def weighted_score(row: dict, weights: list[float]) -> float:
    return sum(w * row[c] for w, c in zip(weights, COMPONENTS)) / sum(weights)


def profile_outputs(components: list[dict], config: dict, peaks: dict) -> tuple[list[dict], list[dict]]:
    """No per-device component omission or reweighting; rank only a complete cohort."""
    rankings, summaries = [], []
    declared = config["uds"]["cohort_devices"]
    for population, policy in (("common", "common"), ("conditional", "common"), ("conditional", "conditional")):
        rows = [r for r in components if r["Population"] == population and r["BoundsPolicy"] == policy]
        if {r["Device"] for r in rows} != set(declared):
            raise ValueError("Component rows do not cover the declared cohort")
        complete = bool(rows) and all(all(r[c] is not None for c in COMPONENTS) for r in rows)
        final = config["uds"]["final_cohort_confirmed"] and all(positive(peaks.get(d)) for d in declared) and complete
        for profile in config["uds"]["profiles"]:
            nums, den = profile["weight_numerators"], profile["weight_denominator"]
            values = {r["Device"]: weighted_score(r, nums) for r in rows} if final else {}
            order = sorted(values, key=lambda d: (-values[d], d))
            status = "scored" if final else "pending_final_int8_cohort"
            for row in rows:
                d = row["Device"]
                rankings.append({"Population": population, "BoundsPolicy": policy, "Profile": profile["priority"],
                                 "Device": d, "UDS": values.get(d),
                                 "Rank": 1 + sum(s > values[d] for s in values.values()) if final else None,
                                 "Status": status})
            top_score = values[order[0]] if order else None
            winner = "|".join(d for d in order if values[d] == top_score) if final else None
            summaries.append({"Population": population, "BoundsPolicy": policy, "Profile": profile["priority"],
                              "Weights": "|".join(f"{n}/{den}" for n in nums),
                              "Winner": winner, "Score": top_score, "Status": status})
    return rankings, summaries


def task_config(task: str, config: dict) -> dict:
    result = deepcopy(config)
    if task == "detection":
        result["classification"] = result["detection"]
        result["uds"]["cohort_devices"] = result["detection"]["cohort_devices"]
    return result


def calculate(task: str, config: dict, rows: list[dict], peaks: dict):
    devices = config["uds"]["cohort_devices"]
    supports = workload_supports(rows, devices)
    models = set(config["classification"]["fixed_n"]["models"])
    levels = config["classification"]["fixed_n"]["levels"]
    fixed, audit = {}, []
    for label, supported in (("common", models & supports["common"]), ("conditional", models)):
        fixed[label], cells = fixed_n_scores(ROOT, devices, supported, levels, config["feasibility_gate"], task)
        audit.extend({"Population": label, **r} for r in cells)
    components, bounds, membership = aggregate_components(rows, config, peaks, fixed["common"], fixed["conditional"])
    rankings, summaries = profile_outputs(components, config, peaks)
    return {"component_scores": components, "normalization_bounds": bounds, "common_membership": membership,
            "fixed_n_contributions": audit, "profile_rankings": rankings, "profile_summary": summaries}


def main() -> None:
    for task in ("classification", "detection"):
        config = task_config(task, load())
        devices = config["uds"]["cohort_devices"]
        rows = build_detailed_base(ROOT, task)
        peaks, metadata = load_peak_metadata(ROOT, devices)
        outputs = calculate(task, config, rows, peaks)
        outputs["peak_metadata_audit"] = metadata
        prefix = "" if task == "classification" else "detection_"
        for name, records in outputs.items():
            write_rows(OUTPUT / f"{prefix}{name}.csv", records)
        from .sensitivity import sensitivity
        sensitivity(task, config, rows, peaks, outputs, OUTPUT)


if __name__ == "__main__":
    main()

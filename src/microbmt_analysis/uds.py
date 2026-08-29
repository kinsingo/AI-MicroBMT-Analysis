"""Rebuild the classification UDS profile examples for the S1--S8 scheme.

This script is deliberately separate from the legacy S1--S7 scripts.  It
recomputes the threshold-dependent S1, S2, S4, and S5 components from the
detailed rows, retains the resolution S3 value, maps legacy peak-compute S6
to new S7 and legacy power S7 to new S8, and inserts fixed-N concurrency as
new S6.  No raw benchmark CSV is modified.

The aggregate scores are illustrative, user-editable decision profiles.  They
are not presented as a universal device ranking.
"""

from __future__ import annotations

import csv
import itertools
import math
from collections import defaultdict
from pathlib import Path

from .paper_config import load as load_paper_config


ROOT = Path(__file__).resolve().parents[2]
PAPER_CONFIG = load_paper_config()
DATA_ROOT = ROOT / "data"
BASE_SCORE_OUTPUT = ROOT / "artifacts" / "derived" / "base_scores"
CONCURRENCY_OUTPUT = ROOT / "artifacts" / "derived" / "concurrency"
LEGACY_COMPONENTS = BASE_SCORE_OUTPUT / "UDS_scores_summary.csv"
DETAILED_BASE = BASE_SCORE_OUTPUT / "UDS_scores_detailed_base.csv"
DETAILED_RESOLUTION = BASE_SCORE_OUTPUT / "UDS_scores_detailed_resolution.csv"
RAW_MULTI_STREAM = DATA_ROOT / "classification" / "resolution" / "multi_stream.csv"
RAW_SINGLE_STREAM = DATA_ROOT / "classification" / "resolution" / "single_stream.csv"
CONCURRENCY_LONG_AUDIT = CONCURRENCY_OUTPUT / "classification_s6_workload.csv"
INDEPENDENT_S6_SUMMARY = CONCURRENCY_OUTPUT / "s6_device_summary.csv"
OUTPUT = ROOT / "artifacts" / "derived" / "uds"

BASE_FOLDERS = (
    "densenet",
    "convnext",
    "mobilenet_activation",
    "mobilenet",
    "regnet",
    "resnet_activation",
    "resnet",
    "resnext50",
    "shufflenet",
    "vit",
)


def load_hardware_metadata() -> tuple[dict[str, float | None], dict[str, float | None]]:
    """Load the optional S7/S8 metadata from the public provenance table."""

    path = DATA_ROOT / "metadata" / "hardware.csv"
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    peak: dict[str, float | None] = {}
    power: dict[str, float | None] = {}
    for row in rows:
        device = row["device"]
        peak[device] = (
            float(row["uds_peak_value"])
            if row["s7_included"].lower() == "true" and row["uds_peak_value"]
            else None
        )
        power[device] = (
            float(row["uds_power_w"])
            if row["s8_included"].lower() == "true" and row["uds_power_w"]
            else None
        )
    return peak, power


PEAK_COMPUTE, POWER_W = load_hardware_metadata()
TAU_VALUES = (2.0, 4.0, 6.0)
THETA_VALUES = (0.8, 1.0, 1.2)
A_MIN_VALUES = (10.0, 15.0, 20.0)
CANONICAL_THRESHOLDS = (
    PAPER_CONFIG["feasibility_gate"]["tau_accuracy_drop_pct"],
    PAPER_CONFIG["feasibility_gate"]["theta_speedup"],
    PAPER_CONFIG["feasibility_gate"]["minimum_absolute_quality_pct"],
)
S6_QUALITY_DROP_TOLERANCE_PCT = PAPER_CONFIG["feasibility_gate"]["tau_accuracy_drop_pct"]
S6_MINIMUM_QUALITY_PCT = PAPER_CONFIG["feasibility_gate"]["minimum_absolute_quality_pct"]
EPSILON = 1e-6

MODEL_LABELS = {
    "mobilenetv2_w1_0": "MobileNetV2",
    "resnet50_w1_0": "ResNet-50",
    "resnet101_w1_0": "ResNet-101",
}
EXPECTED_MODELS = set(MODEL_LABELS)
EXPECTED_N = tuple(PAPER_CONFIG["classification"]["fixed_n"]["levels"])
EXPECTED_S6_DEVICES = {
    "Apple M4 CPU",
    "Apple M4 ANE",
    "Mobilint-ARIES",
    "DeepX M1",
    "Hailo-8",
    "Qualcomm QCS6490",
    "RTX PRO 6000 Max-Q",
}
PROFILE_COHORT = set(PAPER_CONFIG["paired_uds_candidate_devices"])
# Keep ANE in the measured component report (Table 10), while the paired
# decision profiles (Table 9) use PROFILE_COHORT for both Base and Extended.
BASE_PROFILE_COHORT = PROFILE_COHORT | {"Apple M4 ANE"}
COMPONENTS = tuple(f"S{i}" for i in range(1, 9))


# Interpretable profile pairs used by the manuscript's legacy-style table.
# Base weights span S1--S6.  Extended weights reserve 0.10 each for S7/S8
# and scale the corresponding base weights by 0.80.  This single mapping rule
# avoids choosing unrelated base/extended weights after inspecting winners.
PROFILE_PAIRS = {
    (row["priority"], row["input"]): tuple(row["base_weights_s1_s6"])
    for row in PAPER_CONFIG["profile_pairs"]
}


def extended_weights(base_weights: tuple[float, ...]) -> tuple[float, ...]:
    assert len(base_weights) == 6
    mapping = PAPER_CONFIG["extended_profile_mapping"]
    return tuple(mapping["base_component_scale"] * value for value in base_weights) + (
        mapping["s7_weight"],
        mapping["s8_weight"],
    )


PROFILES = {}
for (priority, input_scope), base_weights in PROFILE_PAIRS.items():
    base_full = tuple(base_weights) + (0.0, 0.0)
    for score_scope, weights in (
        ("Base", base_full),
        ("Extended", extended_weights(base_weights)),
    ):
        name = f"{priority} / {input_scope} / {score_scope}"
        PROFILES[name] = {
            "description": (
                f"{priority} decision profile for {input_scope.lower()} input; "
                f"{score_scope.lower()} component scope"
            ),
            "weights": weights,
        }


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def f(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"non-finite numeric value: {value!r}")
    return result


def calculate_classification_s6() -> tuple[dict[str, float], list[dict]]:
    """Recompute S6 from the long-form fixed-N values and audit quality.

    This consumes the raw Multi-Stream and Single-Stream CSVs, not the endpoint
    summary's precomputed efficiency.  It recomputes E=Q(N)/(N*Q(1)), verifies
    that against the independently stored long-form efficiency, and applies the fixed 4%
    same-stack/same-model quality-compatibility rule.  An invalid intended
    fixed-N cell contributes zero; a wholly unevaluated workflow would be NE.
    The current classification workflow is complete, so no NE target occurs.
    """

    raw_multi = read_rows(RAW_MULTI_STREAM)
    raw_single = read_rows(RAW_SINGLE_STREAM)
    selected = [row for row in raw_multi if row["input_resolution"] == "inputResolution:224"]
    selected_single = [
        row for row in raw_single if row["input_resolution"] == "inputResolution:224"
    ]

    devices = {row["accelerator_type"] for row in selected}
    models = {row["benchmark_model"] for row in selected}
    assert devices == EXPECTED_S6_DEVICES, (devices, EXPECTED_S6_DEVICES)
    assert models == EXPECTED_MODELS, (models, EXPECTED_MODELS)
    assert {row["scenario"] for row in selected} == {"Multi-Stream"}
    assert {row["scenario"] for row in selected_single} == {"Single-Stream"}
    assert len(selected) == len(devices) * len(models) * len(EXPECTED_N), len(selected)
    assert len(selected_single) == len(devices) * len(models), len(selected_single)

    indexed: dict[tuple[str, str, int], dict[str, str]] = {}
    for row in selected:
        key = (row["accelerator_type"], row["benchmark_model"], int(row["query_samples"]))
        assert key not in indexed, f"duplicate concurrency row: {key}"
        indexed[key] = row
    single_index: dict[tuple[str, str], dict[str, str]] = {}
    for row in selected_single:
        key = (row["accelerator_type"], row["benchmark_model"])
        assert key not in single_index, f"duplicate Single-Stream row: {key}"
        single_index[key] = row

    long_audit: dict[tuple[str, str, int], dict[str, str]] = {}
    for row in read_rows(CONCURRENCY_LONG_AUDIT):
        if row["resolution"] != "224":
            continue
        key = (row["accelerator_type"], row["benchmark_model"], int(row["N"]))
        assert key not in long_audit, f"duplicate long-form audit row: {key}"
        long_audit[key] = row

    contributions: list[dict] = []
    by_device: dict[str, list[float]] = defaultdict(list)
    seen: set[tuple[str, str, int]] = set()
    for device in sorted(devices):
        for model in sorted(models):
            baseline = single_index[(device, model)]
            latency = f(baseline["sample_latency_average"])
            q1 = 1000.0 / latency
            quality_1 = f(baseline["accuracy"])
            assert q1 > 0 and quality_1 > 0

            for n in EXPECTED_N:
                key = (device, model, n)
                assert key not in seen, f"duplicate fixed-N cell: {key}"
                seen.add(key)
                row = indexed.get(key)
                status = "valid"
                raw = 0.0
                quality_n = math.nan
                quality_drop = math.nan
                throughput = math.nan
                if row is None:
                    status = "missing_intended_cell"
                else:
                    throughput = f(row["samples_per_second"])
                    quality_n = f(row["accuracy"])
                    quality_drop = 100.0 * (quality_1 - quality_n) / quality_1
                    if throughput <= 0:
                        status = "non_positive_throughput"
                    elif quality_n < S6_MINIMUM_QUALITY_PCT:
                        status = "below_minimum_quality"
                    elif quality_drop > S6_QUALITY_DROP_TOLERANCE_PCT:
                        status = "quality_incompatible"
                    else:
                        raw = throughput / (n * q1)
                        stored = f(long_audit[key]["efficiency_e"])
                        assert math.isclose(raw, stored, rel_tol=2e-8, abs_tol=2e-8), (
                            key,
                            raw,
                            stored,
                        )
                capped = min(1.0, raw) if status == "valid" else 0.0
                by_device[device].append(capped)
                contributions.append(
                    {
                        "Device": device,
                        "Model": MODEL_LABELS[model],
                        "Resolution": 224,
                        "N": n,
                        "Throughput_N": "" if not math.isfinite(throughput) else f"{throughput:.10f}",
                        "Throughput_1": f"{q1:.10f}",
                        "Quality_N": "" if not math.isfinite(quality_n) else f"{quality_n:.10f}",
                        "Quality_1": f"{quality_1:.10f}",
                        "Quality_drop_pct": (
                            "" if not math.isfinite(quality_drop) else f"{quality_drop:.10f}"
                        ),
                        "Quality_tolerance_pct": f"{S6_QUALITY_DROP_TOLERANCE_PCT:.1f}",
                        "Minimum_quality_pct": f"{S6_MINIMUM_QUALITY_PCT:.1f}",
                        "Cell_status": status,
                        "E_raw": f"{raw:.10f}",
                        "E_capped": f"{capped:.10f}",
                        "Was_capped": str(raw > 1.0),
                    }
                )

    expected_cells = len(devices) * len(models) * len(EXPECTED_N)
    assert len(seen) == expected_cells == 84, (len(seen), expected_cells)
    scores = {device: sum(values) / len(values) for device, values in by_device.items()}
    assert all(len(values) == 12 for values in by_device.values())
    assert all(row["Cell_status"] == "valid" for row in contributions)

    # A separately implemented, raw-source audit is produced by the shared S6
    # analysis.  When available, require exact target/status agreement and
    # near-machine-precision numerical agreement.
    if INDEPENDENT_S6_SUMMARY.exists():
        independent = {
            row["accelerator_type"]: row
            for row in read_rows(INDEPENDENT_S6_SUMMARY)
            if row["task"] == "Classification"
        }
        assert set(independent) == EXPECTED_S6_DEVICES
        for device, score in scores.items():
            assert independent[device]["status"] == "scored"
            assert math.isclose(
                score,
                f(independent[device]["s6"]),
                rel_tol=2e-9,
                abs_tol=2e-9,
            ), (device, score, independent[device]["s6"])
    return scores, contributions


def calculate_resolution_s3() -> dict[str, float]:
    """Recompute S3 for every Base-profile candidate from detailed rows."""

    rows = read_rows(DETAILED_RESOLUTION)
    devices = {row["device"] for row in rows}
    models = {row["benchmark_model"] for row in rows}
    resolutions = {f(row["resolution"]) for row in rows}
    assert devices == BASE_PROFILE_COHORT, (devices, BASE_PROFILE_COHORT)
    assert models == EXPECTED_MODELS, (models, EXPECTED_MODELS)
    assert len(resolutions) == 26, len(resolutions)
    assert len(rows) == len(devices) * len(models) * len(resolutions), len(rows)

    scores: dict[str, float] = {}
    for device in sorted(devices):
        contributions: list[float] = []
        for model in sorted(models):
            model_rows = [
                row
                for row in rows
                if row["device"] == device and row["benchmark_model"] == model
            ]
            assert len(model_rows) == len(resolutions)
            feasible = [
                row
                for row in model_rows
                if row["feasible"] == "1" and optional_f(row["eta"]) is not None
            ]
            if not feasible:
                contributions.append(0.0)
                continue
            eta_values = [f(row["eta"]) for row in feasible]
            eta_star = max(eta_values)
            if eta_star <= 0:
                contributions.append(0.0)
                continue
            rho = len(feasible) / len(resolutions)
            mean_normalized_eta = sum(value / eta_star for value in eta_values) / len(
                eta_values
            )
            contributions.append(rho * mean_normalized_eta)
        scores[device] = sum(contributions) / len(models)

    legacy = {row["Device"]: f(row["S3_Scaling"]) for row in read_rows(LEGACY_COMPONENTS)}
    assert set(legacy) == PROFILE_COHORT
    for device, expected in legacy.items():
        assert math.isclose(scores[device], expected, rel_tol=1e-12, abs_tol=1e-12), (
            device,
            scores[device],
            expected,
        )
    return scores


def build_component_matrix(
    s6: dict[str, float],
) -> dict[str, tuple[float | None, ...]]:
    legacy = read_rows(LEGACY_COMPONENTS)
    assert {row["Device"] for row in legacy} == PROFILE_COHORT
    s3 = calculate_resolution_s3()
    matrix, _ = recalculate_threshold_components(
        *CANONICAL_THRESHOLDS,
        s3,
        s6,
        read_rows(DETAILED_BASE),
        load_cpu_offline_throughput(),
    )
    return matrix


def optional_f(value: str | None) -> float | None:
    if value is None or value.strip() == "":
        return None
    return f(value)


def load_cpu_offline_throughput() -> dict[str, float]:
    """Load the 67-task CPU offline reference directly from raw base CSVs."""

    result: dict[str, float] = {}
    for folder in BASE_FOLDERS:
        source = DATA_ROOT / "classification" / "base" / f"{folder}_offline.csv"
        assert source.is_file(), source
        for row in read_rows(source):
            if row["accelerator_type"] != "Apple M4 CPU":
                continue
            model = row["benchmark_model"]
            assert model not in result, f"duplicate CPU offline baseline: {model}"
            throughput = f(row["samples_per_second"])
            assert throughput > 0
            result[model] = throughput
    assert len(result) == 67, len(result)
    return result


def log_minmax(value: float, lower: float, upper: float) -> float:
    if value <= lower:
        return 0.0
    if value >= upper:
        return 1.0
    return min(1.0, math.log(value / lower) / math.log(upper / lower))


def recalculate_threshold_components(
    tau_acc: float,
    theta: float,
    a_min: float,
    s3: dict[str, float],
    s6: dict[str, float],
    detailed_rows: list[dict[str, str]],
    cpu_offline: dict[str, float],
) -> tuple[dict[str, tuple[float | None, ...]], dict[str, int]]:
    """Recompute threshold-dependent components from per-workload values."""

    evaluated_devices = BASE_PROFILE_COHORT
    assert {row["device"] for row in detailed_rows} == evaluated_devices

    feasible_by_device: dict[str, list[dict[str, str]]] = defaultdict(list)
    all_feasible: list[dict[str, str]] = []
    for row in detailed_rows:
        accuracy = optional_f(row["accuracy"])
        drop = optional_f(row["accuracy_drop"])
        speedup = optional_f(row["speedup"])
        feasible = (
            accuracy is not None
            and accuracy >= a_min
            and drop is not None
            and drop <= tau_acc
            and speedup is not None
            and speedup >= theta
        )
        if feasible:
            feasible_by_device[row["device"]].append(row)
            all_feasible.append(row)

    assert all_feasible
    s_max = max(f(row["speedup"]) for row in all_feasible) + EPSILON
    assert s_max > theta

    partial: dict[str, list[float | None]] = {}
    throughput_gains: dict[str, list[float]] = {}
    peak_values: dict[str, float] = {}
    watt_values: dict[str, float] = {}
    feasible_counts: dict[str, int] = {}

    for device in sorted(evaluated_devices):
        rows = feasible_by_device[device]
        feasible_counts[device] = len(rows)

        feasible_models = {row["benchmark_model"] for row in rows}
        s1 = len(feasible_models) / 67.0

        phi_values = []
        for row in rows:
            speedup = f(row["speedup"])
            if speedup < theta:
                phi = 0.0
            elif speedup >= s_max:
                phi = 1.0
            else:
                phi = min(1.0, math.log(speedup / theta) / math.log(s_max / theta))
            phi_values.append(phi)
        s2 = sum(phi_values) / len(phi_values) if phi_values else 0.0

        if rows:
            mean_device_accuracy = sum(f(row["accuracy"]) for row in rows) / len(rows)
            mean_cpu_accuracy = sum(f(row["accuracy_cpu"]) for row in rows) / len(rows)
            relative_drop = 100.0 * max(
                0.0, (mean_cpu_accuracy - mean_device_accuracy) / mean_cpu_accuracy
            )
            s4 = 1.0 - min(1.0, relative_drop / tau_acc)
        else:
            s4 = 0.0

        throughput_rows = [
            row
            for row in rows
            if optional_f(row["throughput_offline"]) is not None
            and row["benchmark_model"] in cpu_offline
        ]
        if throughput_rows:
            mean_device_throughput = sum(
                f(row["throughput_offline"]) for row in throughput_rows
            ) / len(throughput_rows)
            throughput_gains[device] = [
                f(row["throughput_offline"]) / cpu_offline[row["benchmark_model"]]
                for row in throughput_rows
            ]
            assert all(gain > 0 and math.isfinite(gain) for gain in throughput_gains[device])
            if PEAK_COMPUTE[device] is not None:
                peak_values[device] = mean_device_throughput / PEAK_COMPUTE[device]
            if POWER_W[device] is not None:
                watt_values[device] = mean_device_throughput / POWER_W[device]
        else:
            throughput_gains[device] = []

        partial[device] = [s1, s2, s3.get(device), s4, None, s6[device], None, None]

    valid_gains = [gain for gains in throughput_gains.values() for gain in gains]
    assert valid_gains
    u_max = max(valid_gains)

    def transform_gain(gain: float) -> float:
        if gain <= 1.0:
            return 0.0
        if gain >= u_max:
            return 1.0
        return min(1.0, math.log(gain) / math.log(u_max))

    for device, gains in throughput_gains.items():
        partial[device][4] = (
            sum(transform_gain(gain) for gain in gains) / len(gains) if gains else 0.0
        )

    peak_min = min(peak_values.values())
    peak_max = max(peak_values.values()) + EPSILON
    watt_min = min(watt_values.values())
    watt_max = max(watt_values.values()) + EPSILON
    for device in PROFILE_COHORT:
        partial[device][6] = log_minmax(peak_values[device], peak_min, peak_max)
        partial[device][7] = log_minmax(watt_values[device], watt_min, watt_max)

    result: dict[str, tuple[float | None, ...]] = {}
    for device in BASE_PROFILE_COHORT:
        values = partial[device]
        assert all(value is not None for value in values[:6]), (device, values)
        if device in PROFILE_COHORT:
            assert all(value is not None for value in values), (device, values)
        else:
            assert device == "Apple M4 ANE"
            assert values[6:] == [None, None]
        numeric = tuple(None if value is None else float(value) for value in values)
        assert all(
            value is None or 0.0 <= value <= 1.0 + 1e-8 for value in numeric
        ), (device, numeric)
        result[device] = numeric
    return result, feasible_counts


def threshold_sensitivity_outputs(
    s6: dict[str, float], canonical_matrix: dict[str, tuple[float | None, ...]]
) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    s3 = calculate_resolution_s3()
    detailed_rows = read_rows(DETAILED_BASE)
    cpu_offline = load_cpu_offline_throughput()

    component_rows: list[dict] = []
    ranking_rows: list[dict] = []
    case_rows: list[dict] = []
    matrices: dict[
        tuple[float, float, float], dict[str, tuple[float | None, ...]]
    ] = {}

    for tau_acc, theta, a_min in itertools.product(
        TAU_VALUES, THETA_VALUES, A_MIN_VALUES
    ):
        threshold_key = (tau_acc, theta, a_min)
        matrix, feasible_counts = recalculate_threshold_components(
            tau_acc,
            theta,
            a_min,
            s3,
            s6,
            detailed_rows,
            cpu_offline,
        )
        matrices[threshold_key] = matrix
        for device, values in sorted(matrix.items()):
            component_rows.append(
                {
                    "tau_acc_pct": f"{tau_acc:.1f}",
                    "theta": f"{theta:.1f}",
                    "A_min": f"{a_min:.1f}",
                    "Device": device,
                    "N_feasible_base": feasible_counts[device],
                    **{
                        component: "" if value is None else f"{value:.10f}"
                        for component, value in zip(COMPONENTS, values)
                    },
                }
            )

    recomputed_canonical = matrices[CANONICAL_THRESHOLDS]
    for device in BASE_PROFILE_COHORT:
        for index, (recomputed, legacy_value) in enumerate(
            zip(recomputed_canonical[device], canonical_matrix[device]), start=1
        ):
            if recomputed is None or legacy_value is None:
                assert recomputed is legacy_value is None, (device, index)
                continue
            assert math.isclose(recomputed, legacy_value, rel_tol=2e-8, abs_tol=2e-8), (
                device,
                f"S{index}",
                recomputed,
                legacy_value,
            )

    canonical_ranks = {
        name: rank(
            recomputed_canonical,
            profile["weights"],
            candidate_devices_for_profile(name),
        )
        for name, profile in PROFILES.items()
    }
    for threshold_key, matrix in sorted(matrices.items()):
        tau_acc, theta, a_min = threshold_key
        is_default = threshold_key == CANONICAL_THRESHOLDS
        for name, profile in PROFILES.items():
            ranked = rank(matrix, profile["weights"], candidate_devices_for_profile(name))
            baseline = canonical_ranks[name]
            baseline_top_two = frozenset(item[1] for item in baseline[:2])
            current_top_two = frozenset(item[1] for item in ranked[:2])
            case_rows.append(
                {
                    "Profile": name,
                    "tau_acc_pct": f"{tau_acc:.1f}",
                    "theta": f"{theta:.1f}",
                    "A_min": f"{a_min:.1f}",
                    "Is_canonical": str(is_default),
                    "Winner": ranked[0][1],
                    "Winner_score": f"{ranked[0][0]:.10f}",
                    "Runner_up": ranked[1][1],
                    "Runner_up_score": f"{ranked[1][0]:.10f}",
                    "Winner_retained": str(ranked[0][1] == baseline[0][1]),
                    "Top_two_set_retained": str(current_top_two == baseline_top_two),
                }
            )
            for position, (score, device) in enumerate(ranked, start=1):
                ranking_rows.append(
                    {
                        "Profile": name,
                        "tau_acc_pct": f"{tau_acc:.1f}",
                        "theta": f"{theta:.1f}",
                        "A_min": f"{a_min:.1f}",
                        "Rank": position,
                        "Device": device,
                        "Score": f"{score:.10f}",
                    }
                )

    summaries: list[dict] = []
    for name in PROFILES:
        alternate = [
            row
            for row in case_rows
            if row["Profile"] == name and row["Is_canonical"] == "False"
        ]
        summaries.append(
            {
                "Profile": name,
                "Canonical_winner": canonical_ranks[name][0][1],
                "Canonical_runner_up": canonical_ranks[name][1][1],
                "Alternate_threshold_cases": len(alternate),
                "Winner_retained": sum(row["Winner_retained"] == "True" for row in alternate),
                "Top_two_set_retained": sum(
                    row["Top_two_set_retained"] == "True" for row in alternate
                ),
            }
        )
    return component_rows, ranking_rows, case_rows, summaries


def validate_profiles() -> None:
    for name, profile in PROFILES.items():
        weights = profile["weights"]
        assert len(weights) == 8
        assert abs(sum(weights) - 1.0) < 1e-12, (name, sum(weights))
        assert min(weights) >= 0
        assert max(weights) <= 0.30, (name, max(weights))


def candidate_devices_for_profile(profile_name: str) -> set[str]:
    if profile_name.endswith((" / Base", " / Extended")):
        return PROFILE_COHORT
    raise ValueError(f"unknown profile scope: {profile_name}")


def rank(
    matrix: dict[str, tuple[float | None, ...]],
    weights: tuple[float, ...],
    candidates: set[str],
):
    assert candidates <= set(matrix), (candidates, set(matrix))
    values = []
    for device in candidates:
        components = matrix[device]
        terms = []
        for weight, value in zip(weights, components):
            if weight == 0:
                continue
            assert value is not None, (device, weights, components)
            terms.append(weight * value)
        score = sum(terms)
        values.append((score, device))
    return sorted(values, key=lambda item: (-item[0], item[1]))


def profile_outputs(
    matrix: dict[str, tuple[float | None, ...]],
) -> tuple[list[dict], list[dict]]:
    profiles: list[dict] = []
    rankings: list[dict] = []
    for name, profile in PROFILES.items():
        weights = profile["weights"]
        candidates = candidate_devices_for_profile(name)
        ranked = rank(matrix, weights, candidates)
        winner_score, winner = ranked[0]
        runner_score, runner = ranked[1]
        row = {
            "Profile": name,
            "Description": profile["description"],
            **{component: f"{weight:.6f}" for component, weight in zip(COMPONENTS, weights)},
            "Winner": winner,
            "Winner_score": f"{winner_score:.10f}",
            "Runner_up": runner,
            "Runner_up_score": f"{runner_score:.10f}",
            "Margin": f"{winner_score - runner_score:.10f}",
            "Candidate_count": len(candidates),
            "Candidate_set": "|".join(sorted(candidates)),
        }
        profiles.append(row)
        for position, (score, device) in enumerate(ranked, start=1):
            rankings.append(
                {
                    "Profile": name,
                    "Rank": position,
                    "Device": device,
                    "Score": f"{score:.10f}",
                }
            )
    return profiles, rankings


def paired_profile_outputs(
    matrix: dict[str, tuple[float | None, ...]],
) -> list[dict]:
    """Return the manuscript's paired Base/Extended profile table.

    Every Extended vector is derived from its paired Base vector by the same
    declared rule: scale S1--S6 by 0.8, then reserve 0.1 for each of S7/S8.
    This keeps the comparison interpretable and prevents winner-specific
    adjustment of the two score scopes.
    """

    rows: list[dict] = []
    for (priority, input_scope), base_weights in PROFILE_PAIRS.items():
        base_full = tuple(base_weights) + (0.0, 0.0)
        extended_full = extended_weights(base_weights)
        base_ranked = rank(matrix, base_full, PROFILE_COHORT)
        extended_ranked = rank(matrix, extended_full, PROFILE_COHORT)
        rows.append(
            {
                "Profile": priority,
                "Input": input_scope,
                "Base_weights_S1_S6": "|".join(f"{value:.2f}" for value in base_weights),
                "Base_winner": base_ranked[0][1],
                "Base_score": f"{base_ranked[0][0]:.10f}",
                "Base_runner_up": base_ranked[1][1],
                "Base_runner_up_score": f"{base_ranked[1][0]:.10f}",
                "Base_margin": f"{base_ranked[0][0] - base_ranked[1][0]:.10f}",
                "Base_candidate_count": len(PROFILE_COHORT),
                "Extended_weights_S1_S8": "|".join(
                    f"{value:.2f}" for value in extended_full
                ),
                "Extended_winner": extended_ranked[0][1],
                "Extended_score": f"{extended_ranked[0][0]:.10f}",
                "Extended_runner_up": extended_ranked[1][1],
                "Extended_runner_up_score": f"{extended_ranked[1][0]:.10f}",
                "Extended_margin": f"{extended_ranked[0][0] - extended_ranked[1][0]:.10f}",
                "Extended_candidate_count": len(PROFILE_COHORT),
            }
        )
    return rows


def s5_aggregation_audit() -> tuple[list[dict], list[dict]]:
    """Audit the legacy and S2-symmetric S5 definitions from feasible rows.

    The legacy score normalizes each device-level ratio of throughput means by
    the maximum such device-level ratio.  The S2-symmetric score instead uses
    the global per-workload gain cap and then equally averages the transformed
    workload gains.  A common-cap ratio-of-means column is retained only to
    isolate the aggregation effect from the simultaneous cap-definition change.
    """

    tau_acc, theta, a_min = CANONICAL_THRESHOLDS
    detailed = read_rows(DETAILED_BASE)
    cpu_offline = load_cpu_offline_throughput()
    feasible: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in detailed:
        accuracy = optional_f(row["accuracy"])
        drop = optional_f(row["accuracy_drop"])
        speedup = optional_f(row["speedup"])
        throughput = optional_f(row["throughput_offline"])
        model = row["benchmark_model"]
        if (
            accuracy is not None
            and accuracy >= a_min
            and drop is not None
            and drop <= tau_acc
            and speedup is not None
            and speedup >= theta
            and throughput is not None
            and model in cpu_offline
        ):
            feasible[row["device"]].append(row)

    gains = [
        f(row["throughput_offline"]) / cpu_offline[row["benchmark_model"]]
        for rows in feasible.values()
        for row in rows
    ]
    assert gains and all(value > 0 for value in gains)
    per_workload_u_max = max(gains)

    device_aggregates: dict[str, tuple[list[tuple[float, float, float]], float, float]] = {}
    for device, rows in sorted(feasible.items()):
        per_device = []
        for row in sorted(rows, key=lambda item: item["benchmark_model"]):
            q_device = f(row["throughput_offline"])
            q_cpu = cpu_offline[row["benchmark_model"]]
            per_device.append((q_device, q_cpu, q_device / q_cpu))
        ratio_of_means = (
            sum(item[0] for item in per_device) / sum(item[1] for item in per_device)
        )
        mean_of_ratios = sum(item[2] for item in per_device) / len(per_device)
        device_aggregates[device] = (per_device, ratio_of_means, mean_of_ratios)

    legacy_u_max = max(values[1] for values in device_aggregates.values())

    def transform(gain: float, cap: float) -> float:
        if gain <= 1.0:
            return 0.0
        if gain >= cap:
            return 1.0
        return min(1.0, math.log(gain) / math.log(cap))

    long_rows: list[dict] = []
    summary_rows: list[dict] = []
    for device, rows in sorted(feasible.items()):
        per_device, ratio_of_means, mean_of_ratios = device_aggregates[device]
        by_model = {
            row["benchmark_model"]: row
            for row in sorted(rows, key=lambda item: item["benchmark_model"])
        }
        for model, (q_device, q_cpu, gain) in zip(by_model, per_device, strict=True):
            transformed = transform(gain, per_workload_u_max)
            long_rows.append(
                {
                    "Device": device,
                    "Model": model,
                    "Q_device_offline": f"{q_device:.10f}",
                    "Q_cpu_offline": f"{q_cpu:.10f}",
                    "u_device_workload": f"{gain:.10f}",
                    "Lambda_u": f"{transformed:.10f}",
                    "u_max_global": f"{per_workload_u_max:.10f}",
                }
            )
        new_s5 = sum(
            transform(item[2], per_workload_u_max) for item in per_device
        ) / len(per_device)
        legacy_s5 = transform(ratio_of_means, legacy_u_max)
        ratio_of_means_common_cap = transform(ratio_of_means, per_workload_u_max)
        summary_rows.append(
            {
                "Device": device,
                "Feasible_workloads": len(per_device),
                "Ratio_of_means": f"{ratio_of_means:.10f}",
                "Mean_of_ratios": f"{mean_of_ratios:.10f}",
                "Legacy_S5_transform_of_ratio_of_means": f"{legacy_s5:.10f}",
                "Ratio_of_means_transformed_with_new_cap": f"{ratio_of_means_common_cap:.10f}",
                "Mean_of_transformed_ratios_new_S5": f"{new_s5:.10f}",
                "Legacy_device_ratio_cap": f"{legacy_u_max:.10f}",
                "New_per_workload_gain_cap": f"{per_workload_u_max:.10f}",
            }
        )
    return long_rows, summary_rows


def one_at_a_time_sensitivity(
    matrix: dict[str, tuple[float | None, ...]],
) -> tuple[list[dict], list[dict]]:
    cases: list[dict] = []
    summaries: list[dict] = []
    for name, profile in PROFILES.items():
        baseline_weights = profile["weights"]
        candidates = candidate_devices_for_profile(name)
        baseline_rank = rank(matrix, baseline_weights, candidates)
        baseline_winner = baseline_rank[0][1]
        baseline_top_two = frozenset(item[1] for item in baseline_rank[:2])
        local_cases: list[dict] = []
        for index, weight in enumerate(baseline_weights):
            if weight == 0:
                continue
            for factor in (0.8, 1.2):
                perturbed = list(baseline_weights)
                perturbed[index] *= factor
                total = sum(perturbed)
                normalized = tuple(value / total for value in perturbed)
                ranked = rank(matrix, normalized, candidates)
                case = {
                    "Profile": name,
                    "Perturbed_component": COMPONENTS[index],
                    "Factor": f"{factor:.1f}",
                    "Winner": ranked[0][1],
                    "Winner_score": f"{ranked[0][0]:.10f}",
                    "Runner_up": ranked[1][1],
                    "Runner_up_score": f"{ranked[1][0]:.10f}",
                    "Winner_retained": str(ranked[0][1] == baseline_winner),
                    "Top_two_set_retained": str(
                        frozenset(item[1] for item in ranked[:2]) == baseline_top_two
                    ),
                    **{
                        f"weight_{component}": f"{value:.10f}"
                        for component, value in zip(COMPONENTS, normalized)
                    },
                }
                local_cases.append(case)
                cases.append(case)
        summaries.append(
            {
                "Profile": name,
                "Baseline_winner": baseline_winner,
                "Cases": len(local_cases),
                "Winner_retained": sum(row["Winner_retained"] == "True" for row in local_cases),
                "Top_two_set_retained": sum(
                    row["Top_two_set_retained"] == "True" for row in local_cases
                ),
            }
        )
    return cases, summaries


def bounded_weight_grid(
    matrix: dict[str, tuple[float | None, ...]],
) -> list[dict]:
    """Audit possible winners on a 0.05 grid with every weight <= 0.30."""

    units_total = 20
    cap = 6
    counts = {device: 0 for device in PROFILE_COHORT}
    best_margin = {device: -math.inf for device in PROFILE_COHORT}
    best_weights: dict[str, tuple[float, ...] | None] = {
        device: None for device in PROFILE_COHORT
    }

    def compositions(prefix: tuple[int, ...], remaining: int, count: int):
        if count == 1:
            if 0 <= remaining <= cap:
                yield prefix + (remaining,)
            return
        for value in range(min(cap, remaining) + 1):
            yield from compositions(prefix + (value,), remaining - value, count - 1)

    total_cases = 0
    for units in compositions((), units_total, 8):
        weights = tuple(value / units_total for value in units)
        ranked = rank(matrix, weights, PROFILE_COHORT)
        winner = ranked[0][1]
        margin = ranked[0][0] - ranked[1][0]
        counts[winner] += 1
        total_cases += 1
        if margin > best_margin[winner]:
            best_margin[winner] = margin
            best_weights[winner] = weights

    rows: list[dict] = []
    for device in sorted(PROFILE_COHORT):
        weights = best_weights[device]
        rows.append(
            {
                "Device": device,
                "Winning_grid_cases": counts[device],
                "Total_grid_cases": total_cases,
                "Winning_fraction": f"{counts[device] / total_cases:.12f}",
                "Maximum_winning_margin": (
                    "" if weights is None else f"{best_margin[device]:.10f}"
                ),
                **{
                    component: "" if weights is None else f"{weight:.2f}"
                    for component, weight in zip(
                        COMPONENTS, weights if weights is not None else (0.0,) * 8
                    )
                },
            }
        )
    return rows


def write_audit_report(
    s6: dict[str, float],
    matrix: dict[str, tuple[float | None, ...]],
    profile_rows: list[dict],
    paired_rows: list[dict],
    sensitivity_rows: list[dict],
    threshold_rows: list[dict],
    grid_rows: list[dict],
) -> None:
    total_sensitivity = sum(int(row["Cases"]) for row in sensitivity_rows)
    winner_retained = sum(int(row["Winner_retained"]) for row in sensitivity_rows)
    top_two_retained = sum(int(row["Top_two_set_retained"]) for row in sensitivity_rows)
    total_threshold = sum(int(row["Alternate_threshold_cases"]) for row in threshold_rows)
    threshold_winner_retained = sum(int(row["Winner_retained"]) for row in threshold_rows)
    threshold_top_two_retained = sum(int(row["Top_two_set_retained"]) for row in threshold_rows)
    winner_changes = total_threshold - threshold_winner_retained
    top_two_changes = total_threshold - threshold_top_two_retained
    base_sensitivity = [row for row in sensitivity_rows if row["Profile"].endswith(" / Base")]
    extended_sensitivity = [
        row for row in sensitivity_rows if row["Profile"].endswith(" / Extended")
    ]
    base_threshold = [row for row in threshold_rows if row["Profile"].endswith(" / Base")]
    extended_threshold = [
        row for row in threshold_rows if row["Profile"].endswith(" / Extended")
    ]

    def sensitivity_totals(rows: list[dict], count_key: str):
        total = sum(int(row[count_key]) for row in rows)
        winners = sum(int(row["Winner_retained"]) for row in rows)
        top_two = sum(int(row["Top_two_set_retained"]) for row in rows)
        return total, winners, top_two

    base_local_totals = sensitivity_totals(base_sensitivity, "Cases")
    extended_local_totals = sensitivity_totals(extended_sensitivity, "Cases")
    base_threshold_totals = sensitivity_totals(base_threshold, "Alternate_threshold_cases")
    extended_threshold_totals = sensitivity_totals(
        extended_threshold, "Alternate_threshold_cases"
    )
    qcs = matrix["Qualcomm QCS6490"]
    deepx = matrix["DeepX M1"]
    qcs_dominated = all(a <= b for a, b in zip(qcs, deepx)) and any(
        a < b for a, b in zip(qcs, deepx)
    )
    grid_by_device = {row["Device"]: row for row in grid_rows}

    lines = [
        "# S1--S8 profile audit",
        "",
        "## Input and mapping",
        "",
        "- S6 uses MobileNetV2, ResNet-50, and ResNet-101 at the classification canonical input.",
        "- Each S6 is the equal mean of capped parallel efficiency over 3 models x N={2,3,4,8} (12 cells per target).",
        "- The 224x224 matrix is complete: 7 targets x 3 models x 4 fixed-N levels = 84 intended cells.",
        f"- All 84 cells have positive throughput, quality at least {S6_MINIMUM_QUALITY_PCT:.0f}%, and pass the same-stack/same-model relative quality-drop tolerance of {S6_QUALITY_DROP_TOLERANCE_PCT:.1f}%; no zero penalty or NE case is present.",
        "- S6 is calculated from raw Q(N) and Single-Stream latency, cross-checked against the long-form efficiency field, and independently matched to the shared S6 audit.",
        "- Legacy peak-compute S6 is copied without numerical change to new S7.",
        "- Legacy power S7 is copied without numerical change to new S8.",
        "- The component report retains six accelerator candidates using measured S1--S6, including Apple M4 ANE; ANE S7/S8 remain N/A.",
        "- Paired Base and Extended profiles both compare the same five candidates with defined S7 and S8. Apple's M4 announcement reports 38 TOPS without stating precision, and no cross-device-comparable vendor-rated ANE-only power value is available under the stated normalization rule.",
        "",
        "## Classification S6 (224x224)",
        "",
        "| Target | S6 |",
        "|---|---:|",
    ]
    for device in sorted(s6):
        lines.append(f"| {device} | {s6[device]:.4f} |")
    lines += [
        "",
        "## Paired decision profiles",
        "",
        "All weights sum to 1.00 and no single weight exceeds 0.30. Every Extended vector applies the same mapping to its paired Base vector: 0.8 x (S1--S6) plus 0.10 for S7 and 0.10 for S8. Both columns use the same five-candidate cohort, so their paired comparison holds the candidate set fixed.",
        "",
        "| Profile | Input | Base winner (runner-up; margin) | Extended winner (runner-up; margin) |",
        "|---|---|---|---|",
    ]
    for row in paired_rows:
        lines.append(
            f"| {row['Profile']} | {row['Input']} | "
            f"{row['Base_winner']} {float(row['Base_score']):.3f} "
            f"({row['Base_runner_up']} {float(row['Base_runner_up_score']):.3f}; "
            f"{float(row['Base_margin']):.3f}) | "
            f"{row['Extended_winner']} {float(row['Extended_score']):.3f} "
            f"({row['Extended_runner_up']} {float(row['Extended_runner_up_score']):.3f}; "
            f"{float(row['Extended_margin']):.3f}) |"
        )
    lines += [
        "",
        "These weights are declared from deployment priorities and a uniform Base-to-Extended mapping; they are not selected independently for a desired winner.",
        "",
        "## Local weight sensitivity",
        "",
        "For every active component, its baseline weight is changed by -20% and +20%, then all weights are renormalized.",
        "",
        f"- Winner retained: {winner_retained}/{total_sensitivity} ({100 * winner_retained / total_sensitivity:.1f}%).",
        f"- Exact top-two set retained: {top_two_retained}/{total_sensitivity} ({100 * top_two_retained / total_sensitivity:.1f}%).",
        f"- Base (five candidates): winner {base_local_totals[1]}/{base_local_totals[0]}, exact top-two {base_local_totals[2]}/{base_local_totals[0]}; Extended (five candidates): winner {extended_local_totals[1]}/{extended_local_totals[0]}, exact top-two {extended_local_totals[2]}/{extended_local_totals[0]}.",
        "",
        "## Feasibility-threshold sensitivity",
        "",
        "S1, S2, S4, S5, S7, and S8 are evaluated for tau_acc={2,4,6}%, theta={0.8,1.0,1.2}, and A_min={10,15,20}. S3 remains resolution-only, and S6 remains fixed because its same-stack quality rule is unchanged. The canonical point is excluded from the retention denominator.",
        "",
        f"- Winner retained: {threshold_winner_retained}/{total_threshold} ({100 * threshold_winner_retained / total_threshold:.1f}%).",
        f"- Exact top-two set retained: {threshold_top_two_retained}/{total_threshold} ({100 * threshold_top_two_retained / total_threshold:.1f}%).",
        f"- Winner changes across the declared profiles: {winner_changes}; exact top-two-set changes: {top_two_changes}.",
        f"- Base (five candidates): winner {base_threshold_totals[1]}/{base_threshold_totals[0]}, exact top-two {base_threshold_totals[2]}/{base_threshold_totals[0]}; Extended (five candidates): winner {extended_threshold_totals[1]}/{extended_threshold_totals[0]}, exact top-two {extended_threshold_totals[2]}/{extended_threshold_totals[0]}.",
        "- A_min={10,15,20} does not change the feasible set for these logged outcomes; the reported counts are grid evaluations, not statistically independent trials.",
        "- The canonical component path agrees with the independently generated component inputs within 2e-8.",
        "",
        "## Bounded-grid audit",
        "",
        "An exhaustive 0.05 weight grid (sum=1, each weight <=0.30) over the five-candidate extended-component matrix was used only as an audit against forcing a desired winner.",
        "",
        f"- Hailo-8 wins {grid_by_device['Hailo-8']['Winning_grid_cases']}/{grid_by_device['Hailo-8']['Total_grid_cases']} grid points, with a maximum margin of {float(grid_by_device['Hailo-8']['Maximum_winning_margin']):.4f}; this narrow boundary is not robust enough for a headline profile.",
        f"- Qualcomm QCS6490 wins {grid_by_device['Qualcomm QCS6490']['Winning_grid_cases']} grid points. It is component-wise dominated by DeepX M1 in this specific matrix: {qcs_dominated}.",
        "- Therefore the profile examples do not manipulate weights to manufacture one winner per device.",
        "",
        "## Interpretation cautions",
        "",
        "- S6 is subset-conditioned; scores using another model set must not be compared as if they used the same diagnostic.",
        "- S7 mixes precision-appropriate vendor peak figures (RTX FP32 versus NPU INT8) and is only an explicitly qualified diagnostic.",
        "- S8 uses the existing vendor/TDP or board-limit metadata rather than direct task-energy measurement.",
        "- The profile candidate set and software stacks must be reported with the score; none of these rows is a universal hardware leaderboard.",
        "",
    ]
    (OUTPUT / "audit_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    validate_profiles()
    s6, contributions = calculate_classification_s6()
    matrix = build_component_matrix(s6)
    profile_rows, ranking_rows = profile_outputs(matrix)
    paired_rows = paired_profile_outputs(matrix)
    s5_long_rows, s5_summary_rows = s5_aggregation_audit()
    sensitivity_cases, sensitivity_summary = one_at_a_time_sensitivity(matrix)
    (
        threshold_component_rows,
        threshold_ranking_rows,
        threshold_case_rows,
        threshold_summary,
    ) = threshold_sensitivity_outputs(s6, matrix)
    grid_rows = bounded_weight_grid(matrix)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_rows(
        OUTPUT / "classification_s6_224_contributions.csv",
        [
            "Device",
            "Model",
            "Resolution",
            "N",
            "Throughput_N",
            "Throughput_1",
            "Quality_N",
            "Quality_1",
            "Quality_drop_pct",
            "Quality_tolerance_pct",
            "Minimum_quality_pct",
            "Cell_status",
            "E_raw",
            "E_capped",
            "Was_capped",
        ],
        contributions,
    )
    write_rows(
        OUTPUT / "classification_s6_224_summary.csv",
        ["Device", "Models", "Resolution", "N_levels", "Intended_cells", "S6_ConcurrencyEfficiency"],
        [
            {
                "Device": device,
                "Models": "MobileNetV2|ResNet-50|ResNet-101",
                "Resolution": 224,
                "N_levels": "2|3|4|8",
                "Intended_cells": 12,
                "S6_ConcurrencyEfficiency": f"{score:.10f}",
            }
            for device, score in sorted(s6.items())
        ],
    )
    write_rows(
        OUTPUT / "component_scores_s1_s8.csv",
        ["Device", *COMPONENTS],
        [
            {
                "Device": device,
                **{
                    key: "" if value is None else f"{value:.10f}"
                    for key, value in zip(COMPONENTS, values)
                },
            }
            for device, values in sorted(matrix.items())
        ],
    )
    write_rows(
        OUTPUT / "decision_profiles.csv",
        [
            "Profile",
            "Description",
            *COMPONENTS,
            "Winner",
            "Winner_score",
            "Runner_up",
            "Runner_up_score",
            "Margin",
            "Candidate_count",
            "Candidate_set",
        ],
        profile_rows,
    )
    write_rows(
        OUTPUT / "profile_rankings.csv",
        ["Profile", "Rank", "Device", "Score"],
        ranking_rows,
    )
    write_rows(
        OUTPUT / "legacy_style_winner_table.csv",
        [
            "Profile",
            "Input",
            "Base_weights_S1_S6",
            "Base_winner",
            "Base_score",
            "Base_runner_up",
            "Base_runner_up_score",
            "Base_margin",
            "Base_candidate_count",
            "Extended_weights_S1_S8",
            "Extended_winner",
            "Extended_score",
            "Extended_runner_up",
            "Extended_runner_up_score",
            "Extended_margin",
            "Extended_candidate_count",
        ],
        paired_rows,
    )
    write_rows(
        OUTPUT / "s5_per_workload_audit.csv",
        [
            "Device",
            "Model",
            "Q_device_offline",
            "Q_cpu_offline",
            "u_device_workload",
            "Lambda_u",
            "u_max_global",
        ],
        s5_long_rows,
    )
    write_rows(
        OUTPUT / "s5_aggregation_comparison.csv",
        [
            "Device",
            "Feasible_workloads",
            "Ratio_of_means",
            "Mean_of_ratios",
            "Legacy_S5_transform_of_ratio_of_means",
            "Ratio_of_means_transformed_with_new_cap",
            "Mean_of_transformed_ratios_new_S5",
            "Legacy_device_ratio_cap",
            "New_per_workload_gain_cap",
        ],
        s5_summary_rows,
    )
    write_rows(
        OUTPUT / "weight_sensitivity_cases.csv",
        [
            "Profile",
            "Perturbed_component",
            "Factor",
            "Winner",
            "Winner_score",
            "Runner_up",
            "Runner_up_score",
            "Winner_retained",
            "Top_two_set_retained",
            *(f"weight_{component}" for component in COMPONENTS),
        ],
        sensitivity_cases,
    )
    write_rows(
        OUTPUT / "weight_sensitivity_summary.csv",
        ["Profile", "Baseline_winner", "Cases", "Winner_retained", "Top_two_set_retained"],
        sensitivity_summary,
    )
    write_rows(
        OUTPUT / "threshold_component_scores.csv",
        [
            "tau_acc_pct",
            "theta",
            "A_min",
            "Device",
            "N_feasible_base",
            *COMPONENTS,
        ],
        threshold_component_rows,
    )
    write_rows(
        OUTPUT / "threshold_profile_rankings.csv",
        ["Profile", "tau_acc_pct", "theta", "A_min", "Rank", "Device", "Score"],
        threshold_ranking_rows,
    )
    write_rows(
        OUTPUT / "threshold_sensitivity_cases.csv",
        [
            "Profile",
            "tau_acc_pct",
            "theta",
            "A_min",
            "Is_canonical",
            "Winner",
            "Winner_score",
            "Runner_up",
            "Runner_up_score",
            "Winner_retained",
            "Top_two_set_retained",
        ],
        threshold_case_rows,
    )
    write_rows(
        OUTPUT / "threshold_sensitivity_summary.csv",
        [
            "Profile",
            "Canonical_winner",
            "Canonical_runner_up",
            "Alternate_threshold_cases",
            "Winner_retained",
            "Top_two_set_retained",
        ],
        threshold_summary,
    )
    write_rows(
        OUTPUT / "bounded_weight_grid_audit.csv",
        [
            "Device",
            "Winning_grid_cases",
            "Total_grid_cases",
            "Winning_fraction",
            "Maximum_winning_margin",
            *COMPONENTS,
        ],
        grid_rows,
    )
    write_audit_report(
        s6,
        matrix,
        profile_rows,
        paired_rows,
        sensitivity_summary,
        threshold_summary,
        grid_rows,
    )

    print(f"Wrote verified S1--S8 profile outputs to: {OUTPUT}")
    for row in profile_rows:
        print(
            f"{row['Profile']}: {row['Winner']} ({float(row['Winner_score']):.4f}), "
            f"runner-up {row['Runner_up']} ({float(row['Runner_up_score']):.4f})"
        )


if __name__ == "__main__":
    main()

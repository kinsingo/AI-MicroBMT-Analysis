"""Decision sensitivity and top-two score decompositions on the common supports."""
from copy import deepcopy
from itertools import product

from .base_scores import ROOT, build_detailed_base, write_rows
from .uds import COMPONENTS, calculate, weighted_score


def common_components(outputs):
    return [r for r in outputs["component_scores"] if r["Population"] == "common"]


def profile_scores(components, weights):
    if any(r[k] is None for r in components for k in COMPONENTS):
        return []
    return sorted(
        ((r["Device"], weighted_score(r, weights)) for r in components),
        key=lambda pair: (-pair[1], pair[0])
    )


def sensitivity(task, config, rows, peaks, canonical, folder):
    settings = config["sensitivity"]
    prefix = "" if task == "classification" else "detection_"
    profiles = config["uds"]["profiles"]
    base = common_components(canonical)
    indexed = {row["Device"]: row for row in base}
    comparisons, contributions = [], []

    def record(kind, setting, mode, profile, components, weights, target=comparisons):
        confirmed = config["uds"]["final_cohort_confirmed"]
        ordered = profile_scores(components, weights) if confirmed else []
        original = profile_scores(base, profile["weight_numerators"]) if confirmed else []
        score = ordered[0][1] if ordered else None
        winner = "|".join(d for d,s in ordered if s == score) if ordered else None
        previous = "|".join(d for d,s in original if s == original[0][1])
        second, second_score = ordered[1] if len(ordered) > 1 else (None, None)
        target.append({"Experiment": kind, "Setting": setting, "SupportAndBounds": mode,
                            "Profile": profile["priority"], "Winner": winner, "Score": score,
                            "RunnerUp": second, "RunnerUpScore": second_score,
                            "Margin": score-second_score if second_score is not None else None,
                            "RetainsOriginalWinner": int(previous == winner) if ordered and original else None,
                            "CommonModels": components[0]["PerformanceCount"] if components else 0,
                            "OfflineModels": components[0]["OfflineCount"] if components else 0,
                            "FixedNModels": components[0]["FixedNModelCount"] if components else 0})
        return ordered

    for p in profiles:
        w = p["weight_numerators"]
        order = record("canonical", "declared", "common", p, base, w)
        for i,k in enumerate(COMPONENTS):
            a = order[0][0] if order else None
            b = order[1][0] if len(order) > 1 else None
            diff = indexed[a][k]-indexed[b][k] if b is not None else None
            contributions.append({"Profile": p["priority"], "Winner": a, "RunnerUp": b, "Component": k,
                                  "Weight": w[i]/sum(w), "ComponentDifference":diff,
                                  "Contribution": w[i]*diff/sum(w) if diff is not None else None})
            for multiplier in settings["weight_multipliers"]:
                changed = w.copy()
                changed[i] *= multiplier
                record("weight", f"{k} x {multiplier}", "fixed", p, base, changed)

    for tau,theta,floor in product(settings["accuracy_drop_pct"], settings["theta_speedup"],
                                   settings["minimum_absolute_quality_pct"]):
        gate = {"tau_accuracy_drop_pct": tau, "theta_speedup": theta, "minimum_absolute_quality_pct": floor}
        if gate == config["feasibility_gate"]:
            continue
        c = deepcopy(config)
        c["feasibility_gate"] = gate
        alternative = build_detailed_base(ROOT, task, gate)
        components = common_components(calculate(task, c, alternative, peaks))
        for p in profiles:
            record("gate", f"loss={tau},speedup={theta},floor={floor}", "recomputed", p, components, p["weight_numerators"])

    for device in config["uds"]["cohort_devices"]:
        retained = [r for r in base if r["Device"] != device]
        c = deepcopy(config)
        c["uds"]["cohort_devices"].remove(device)
        alternative = [r for r in rows if r["device"] != device]
        recomputed = common_components(calculate(task, c, alternative, peaks))
        for p in profiles:
            for mode, components in (("fixed", retained), ("recomputed", recomputed)):
                record("omit_stack", device, mode, p, components, p["weight_numerators"])
    write_rows(folder/f"{prefix}sensitivity.csv", comparisons)
    write_rows(folder/f"{prefix}top_two_contributions.csv", contributions)
    if task == "classification":
        explored = []
        for example in settings["classification_posthoc_profiles"]:
            weights = example["weight_numerators"]
            record("canonical", "post_hoc", "common", example, base, weights, explored)
            for i, component in enumerate(COMPONENTS):
                for multiplier in settings["weight_multipliers"]:
                    changed = weights.copy()
                    changed[i] *= multiplier
                    record("weight", f"{component} x {multiplier}", "fixed", example, base, changed, explored)
        write_rows(folder/"posthoc_profile_sensitivity.csv", explored)

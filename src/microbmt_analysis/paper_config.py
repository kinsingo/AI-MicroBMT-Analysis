"""Load and validate declared benchmark populations and six-component UDS."""
from __future__ import annotations
import json
import math
from functools import lru_cache
from pathlib import Path

@lru_cache(maxsize=1)
def load() -> dict:
    path = Path(__file__).resolve().parents[2] / "config" / "paper.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    gate = config["feasibility_gate"]
    if gate["theta_speedup"] <= 0 or gate["tau_accuracy_drop_pct"] <= 0:
        raise ValueError(f"Invalid feasibility gate: {gate}")
    if not 0 <= gate["minimum_absolute_quality_pct"] <= 100:
        raise ValueError(f"Invalid quality floor: {gate}")
    uds = config["uds"]
    if tuple(uds["components"]) != tuple(f"S{i}" for i in range(1, 7)):
        raise ValueError("UDS requires declared S1--S6 component IDs")
    if not uds["cohort_devices"] or len(set(uds["cohort_devices"])) != len(uds["cohort_devices"]):
        raise ValueError("UDS cohort must contain unique device IDs")
    names = set()
    for profile in [*uds["profiles"], *config["sensitivity"]["classification_posthoc_profiles"]]:
        numerators = profile["weight_numerators"]
        denominator = profile["weight_denominator"]
        if (len(numerators) != 6 or denominator <= 0 or any(v < 0 for v in numerators)
                or not math.isclose(sum(numerators), denominator, abs_tol=1e-12)):
            raise ValueError(f"Invalid profile: {profile}")
        if profile["priority"] in names:
            raise ValueError("Duplicate profile name")
        names.add(profile["priority"])
    return config

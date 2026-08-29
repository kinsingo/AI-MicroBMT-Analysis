"""Load and validate the versioned manuscript analysis declaration."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def load() -> dict:
    root = Path(__file__).resolve().parents[2]
    path = root / "config" / "paper.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    gate = config["feasibility_gate"]
    if gate != {
        "theta_speedup": 1.0,
        "tau_accuracy_drop_pct": 4.0,
        "minimum_absolute_quality_pct": 15.0,
    }:
        raise ValueError(f"Unexpected release gate: {gate}")
    for profile in config["profile_pairs"]:
        weights = profile["base_weights_s1_s6"]
        if len(weights) != 6 or not math.isclose(sum(weights), 1.0, abs_tol=1e-12):
            raise ValueError(f"Invalid Base profile weights: {profile}")
    mapping = config["extended_profile_mapping"]
    if not math.isclose(
        mapping["base_component_scale"] + mapping["s7_weight"] + mapping["s8_weight"],
        1.0,
        abs_tol=1e-12,
    ):
        raise ValueError(f"Invalid Extended mapping: {mapping}")
    return config

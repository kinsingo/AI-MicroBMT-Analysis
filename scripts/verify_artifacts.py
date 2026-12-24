#!/usr/bin/env python3
"""Verify measurement integrity and independently check the reported campaign results."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import struct
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import mean, median

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from microbmt_analysis.validation import release_files, run_artifacts, validate_data_manifest, scan_public_tree

class VerificationError(RuntimeError):
    """A revision output violated its declared contract."""

def require(condition: bool, message: str) -> None:
    if not condition:
        raise VerificationError(message)

def artifact_root() -> Path:
    return REPO_ROOT / "artifacts" / "revision"

def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read_csv(path: Path) -> list[dict[str, str]]:
    require(path.is_file(), f"Missing CSV: {path}")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def validate_deployment_sources() -> str:
    root = (REPO_ROOT / "deployment").resolve()
    rows = read_csv(root / "source_manifest.csv")
    paths = {r["relative_path"] for r in rows}
    require(bool(rows) and len(rows) == len(paths), "Empty or duplicate deployment source declaration")
    expected = {p.relative_to(root).as_posix() for p in release_files(root) if p != root / "source_manifest.csv"}
    require(paths == expected, f"Deployment manifest coverage mismatch: {sorted(paths ^ expected)}")
    for row in rows:
        path = (root / row["relative_path"]).resolve()
        require(path.is_relative_to(root) and path.is_file(), "Missing or out-of-tree deployment source")
        require(sha256(path) == row["release_sha256"], f"Deployment source hash mismatch: {row['relative_path']}")
    return f"Deployment source integrity: {len(paths)} packaged files PASS"

def validate_run_manifest() -> str:
    path = artifact_root() / "audits/run_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    require(manifest.get("component_ids") == [f"S{i}" for i in range(1, 7)], "Run manifest does not declare S1--S6")
    require(set(manifest.get("inputs", {})) == {"data/manifest.csv", "data/metadata/hardware.csv", "config/paper.json"}, "Run provenance is missing an input declaration")
    for relative, digest in manifest["inputs"].items():
        require(sha256(REPO_ROOT / relative) == digest, f"Run input declaration changed: {relative}")
    entries = manifest["artifacts"]
    declared = {entry["path"] for entry in entries}
    require(manifest["artifact_count"] == len(entries) == len(declared), "Run manifest artifact count or duplicate path")
    expected = {path.relative_to(REPO_ROOT).as_posix() for path in run_artifacts(REPO_ROOT)}
    require(declared == expected, f"Run manifest coverage mismatch: {sorted(declared ^ expected)}")
    for entry in manifest["artifacts"]:
        relative = Path(entry["path"])
        target = (REPO_ROOT / relative).resolve()
        require(not relative.is_absolute() and target.is_relative_to(artifact_root().resolve()), "Run artifact escapes revision folder")
        require(target.stat().st_size == entry["bytes"] and sha256(target) == entry["sha256"],
                f"Run artifact size or hash mismatch: {relative}")
    return "Revision artifact provenance hashes PASS"

def validate_components() -> list[str]:
    folder = artifact_root() / "uds"
    rows = read_csv(folder / "component_scores.csv")
    require(bool(rows), "Empty component comparison")
    required = {"Device", "Population", "BoundsPolicy", "S1", "S2", "S3", "S4", "S5", "S6", "Status"}
    require(required.issubset(rows[0]), "Component schema missing final IDs or population metadata")
    require(not {"S7", "S8"}.intersection(rows[0]), "Removed components remain active")
    groups = defaultdict(list)
    for row in rows:
        require(row["Population"] in ("common", "conditional"), "Unknown component population")
        groups[row["Population"], row["BoundsPolicy"]].append(row)
        for name in (f"S{i}" for i in range(1, 7)):
            if row[name] not in ("", "N/A", "NA"):
                value = float(row[name])
                require(math.isfinite(value) and 0 <= value <= 1 + 1e-9, f"Invalid {row['Device']} {name}")
        require(int(row["SuiteCount"]) == 67, "Coverage denominator is not the full base suite")
        require(math.isclose(float(row["S1"]), int(row["FeasibleCount"]) / 67, abs_tol=1e-10), "S1 differs from full-suite coverage")
    require(("common", "common") in groups and ("conditional", "common") in groups, "Common/conditional same-bounds comparison is missing")
    cohort = {row["Device"] for row in groups["common", "common"]}
    for population in ("common", "conditional"):
        require({r["Device"] for r in groups[population, "common"]} == cohort, "Compared cohorts differ")
    for column in ("PerformanceCount", "OfflineCount", "FixedNModelCount", "FixedNCellCount"):
        require(len({row[column] for row in groups["common", "common"]}) == 1, f"Unequal common support: {column}")
    membership = read_csv(folder / "common_membership.csv")
    require(bool(membership), "No common workload membership audit")
    for column in ("WorkloadID", "Device", "GatePassed", "InCommon", "InOfflineSupport", "InFixedNSupport", "Reason"):
        require(column in membership[0], f"Membership lacks {column}")
    bounds = read_csv(folder / "normalization_bounds.csv")
    require(bool(bounds), "No normalization-bounds audit")
    return ["Six bounded components, full-suite coverage, common support and same-bounds conditional comparison PASS"]

def validate_profiles() -> list[str]:
    folder = artifact_root() / "uds"
    config = json.loads((REPO_ROOT / "config/paper.json").read_text(encoding="utf-8"))
    rows = read_csv(folder / "profile_summary.csv")
    expected = {
        "Accuracy-first": [16, 12, 24, 12, 16, 10],
        "Latency-first": [16, 24, 12, 12, 16, 10],
        "Throughput-first": [16, 12, 12, 24, 16, 10],
        "Concurrency-first": [20, 8, 8, 20, 24, 10],
    }
    require({row["Profile"] for row in rows} == set(expected), "The four declared profiles are missing")
    for row in rows:
        raw = row["Weights"]
        weights = json.loads(raw) if raw.startswith("[") else [float(Fraction(value)) for value in raw.split("|")]
        require(len(weights) == 6 and math.isclose(sum(weights), 1.0, abs_tol=1e-12), "Invalid six-component profile weights")
        require(all(math.isclose(a, b / 90, abs_tol=1e-10) for a, b in zip(weights, expected[row["Profile"]])), "Profile differs from declared plan")
        if row["Status"] == "scored":
            require(config["uds"]["final_cohort_confirmed"], "A final winner is reported before cohort confirmation")
        else:
            require(not row["Winner"] and not row["Score"], "A provisional profile claims a winner")
    rankings = read_csv(folder / "profile_rankings.csv")
    for row in rankings:
        if row["Status"] != "scored":
            require(not row["UDS"] and not row["Rank"], "A provisional candidate was assigned a final score/rank")
    return ["Four declared six-weight profiles PASS"]


def validate_detection_components() -> list[str]:
    rows = read_csv(artifact_root() / "uds/detection_component_scores.csv")
    require(bool(rows), "Missing separate detection component comparison")
    measured = rows
    require({r["Device"] for r in rows} == {"Mobilint-ARIES", "DeepX M1", "Hailo-8"}, "Incorrect detection cohort")
    for row in measured:
        require(int(row["SuiteCount"]) == 20, "Detection coverage uses a classification denominator")
        require(math.isclose(float(row["S1"]), int(row["FeasibleCount"]) / 20, abs_tol=1e-10), "Detection coverage disagrees with its full suite")
    common = [row for row in measured if row["Population"] == "common"]
    for column in ("PerformanceCount", "OfflineCount", "FixedNModelCount", "FixedNCellCount"):
        require(len({row[column] for row in common}) == 1, f"Detection common support differs between candidates: {column}")
    require((artifact_root() / "uds/detection_common_membership.csv").is_file(), "Detection common support is not independently audited")
    return ["Separate three-stack detection support and full-suite denominator PASS"]

def png_dimensions(path: Path) -> tuple[int, int]:
    header = path.read_bytes()[:24]
    require(header[:8] == b"\x89PNG\r\n\x1a\n", f"Not a PNG: {path.name}")
    return struct.unpack(">II", header[16:24])

def validate_figures() -> list[str]:
    root = artifact_root()
    figures = list((root / "figures").glob("*"))
    require(bool(figures), "No revision figures generated")
    require(not any("resolution_scaling" in p.name for p in root.rglob("*")), "A Resolution Sweep output remains active")
    for path in figures:
        require(path.stat().st_size > 0, f"Empty figure: {path.name}")
        if path.suffix == ".png":
            require(all(d > 100 for d in png_dimensions(path)), f"Invalid Figure dimensions: {path.name}")
        elif path.suffix == ".pdf":
            require(path.read_bytes().startswith(b"%PDF"), f"Invalid PDF: {path.name}")
    require((root / "figures/classification_fixed_n_224.pdf").is_file(), "No fixed-N publication Figure")
    source = read_csv(root / "concurrency/classification_s5_workload.csv")
    require(len(source) == 72 and all(float(row["resolution"]) == 224 for row in source), "Fixed-N Figure population is not the intended 224-only 72-cell matrix")
    plot = read_csv(root / "concurrency/classification_fixed_n_224_plot_data.csv")
    measured = [row for row in plot if row["N"] in ("2", "3", "4", "8")]
    require(len(plot) == 108 and len(measured) == 72, "Fixed-N Figure lost a measured point, N=1 baseline, or Offline comparison point")
    radar = json.loads((root / "audits/detection_radar_audit.json").read_text(encoding="utf-8"))
    require(radar["offline_fallback_used"] is False, "Forbidden Single-Stream fallback for Offline radar")
    radar_rows = read_csv(root / "detection_radar/detection_radar_plot_data.csv")
    require(len(radar_rows) == 120, "Detection radar lost intended model/scenario/device cells")
    require(sum(r["status"] == "measured" for r in radar_rows) == 114, "Unexpected number of measured radar cells")
    for row in radar_rows:
        if row["status"] == "missing_deployment":
            require(not row["throughput_original"] and not row["throughput_scaled"], "Missing measurement was materialized")
    return ["Retained figures, 224-only fixed-N support, and detection missing-data policy PASS"]

def validate_tables() -> list[str]:
    paths = list((artifact_root() / "tables").glob("*.tex"))
    require(bool(paths), "No revision LaTeX tables")
    for path in paths:
        content = path.read_text(encoding="utf-8")
        require(content.count(r"\begin{tabular}") == content.count(r"\end{tabular}") == 1, f"Invalid tabular structure: {path.name}")
        require("Extended" not in content and "S8" not in content, f"Obsolete scoring labels: {path.name}")
        alignment = re.search(r"\\begin\{tabular\}\{([lcr]+)\}", content)
        if alignment:
            columns = len(alignment.group(1))
            for line in content.splitlines():
                if line.rstrip().endswith(r"\\"):
                    require(len(re.findall(r"(?<!\\)&", line)) + 1 == columns, f"Misaligned table row: {path.name}")
    return ["Revision table structure and six-component labels PASS"]

def validate_final_numbers(data: dict) -> list[str]:
    contract = json.loads((REPO_ROOT / "expected/revision_contract.json").read_text(encoding="utf-8"))
    config = json.loads((REPO_ROOT / "config/paper.json").read_text(encoding="utf-8"))
    require(config["uds"]["components"]["S6"] == contract["s6_definition"], "Unexpected S6 definition")
    peaks = {r["device"]: float(r["reported_peak_tops"]) for r in read_csv(REPO_ROOT / "data/metadata/hardware.csv")}
    for k in ("measurement_files", "measurement_rows"):
        require(data[k] == contract[k], f"Unexpected {k}")
    summary = read_csv(artifact_root() / "base_scores/host_cpu_feasibility.csv")
    for task in ("classification", "detection"):
        prefix = "" if task == "classification" else "detection_"
        c = contract[task]
        uds = artifact_root() / "uds"
        case_file = "detailed_base.csv" if task == "classification" else "detection_detailed_base.csv"
        details = read_csv(artifact_root() / "base_scores" / case_file)
        require(len(details) == c["cells"], "Unexpected intended decision count")
        members = defaultdict(set)
        host_members = defaultdict(set)
        measured = defaultdict(set)
        for r in details:
            d,m = r["device"],r["benchmark_model"]
            if r["case"] == "C1": members[d].add(m)
            if r["host_case"] == "C1": host_members[d].add(m)
            if r["latency_singlestream"] and r["throughput_offline"]: measured[d].add(m)
        require(len(set.intersection(*members.values())) == c["common"], "Unexpected common gate")
        require(len(set.intersection(*host_members.values())) == c["host_common"], "Unexpected local gate")
        require(len(set.intersection(*measured.values())) == c["measured_common"], "Unexpected measured-common set")
        rows = [r for r in summary if r["Task"] == task]
        require(len(rows) == c["candidates"], "Wrong number of host references")
        for r in rows:
            for field, suffix in (("Common","_cases"),("Host","_host_cases")):
                require([int(r[f"{field}_C{i}"]) for i in range(1,5)] == contract[task+suffix][r["Device"]], "Case breakdown changed")
                require(math.isclose(float(r[f"{field}_S1"]), int(r[f"{field}_C1"])/c["suite"]),
                        "Appendix B coverage disagrees with its feasible count")
        if task == "detection":
            hailo = next(r for r in details if r["device"] == "Hailo-8" and r["benchmark_model"] == "yolo12n")
            require(hailo["host_cpu"] == "Hailo-8 (CPU)" and round(float(hailo["host_latency"]),2) == 269.25
                    and round(float(hailo["host_accuracy"]),2) == 55.77
                    and not hailo["latency_singlestream"] and not hailo["throughput_offline"]
                    and hailo["case"] == hailo["host_case"] == "C4",
                    "Hailo-8 YOLO12-N host measurement or accelerator deployment failure changed")
        components = read_csv(uds / f"{prefix}component_scores.csv")
        scores = {(r["Population"],r["BoundsPolicy"],r["Device"]): r for r in components}
        throughputs = {(r["device"],r["benchmark_model"]): float(r["throughput_offline"])
                       for r in details if r["throughput_offline"] and float(r["throughput_offline"]) > 0
                       and r["throughput_cpu"] and float(r["throughput_cpu"]) > 0}
        shared = set.intersection(*members.values())
        shared = {m for m in shared if all((d,m) in throughputs for d in members)}
        efficiencies = {}
        for d, own in members.items():
            for policy, models in (("common",shared), ("conditional",{m for m in own if (d,m) in throughputs})):
                efficiencies[policy,d] = mean(throughputs[d,m] for m in models)/peaks[d]
        for r in components:
            d, policy = r["Device"], r["BoundsPolicy"]
            denominator = max(efficiencies[policy,device] for device in members)
            reference_devices = {d0 for d0 in members if efficiencies[policy,d0] == denominator}
            raw = efficiencies[r["Population"],d] / denominator
            expected_s6 = min(1.0, raw) if r["Population"] == "conditional" and policy == "common" else raw
            require(math.isclose(float(r["SamplesPerSecondPerTOPS"]),efficiencies[r["Population"],d],abs_tol=1e-12)
                    and math.isclose(float(r["S6Reference"]),denominator,abs_tol=1e-12)
                    and set(r["S6ReferenceDevice"].split("|")) == reference_devices
                    and math.isclose(float(r["S6RawRatio"]),raw,abs_tol=1e-12)
                    and int(r["S6ExceededReference"]) == int(raw > 1)
                    and math.isclose(float(r["S6"]),expected_s6,abs_tol=1e-12), "Peak normalization disagrees with model-level data")
            require(all(0 <= float(r[f"S{i}"]) <= 1 for i in range(1,7)), "Missing or unbounded score")
            if r["Population"] == "common":
                require(round(float(r["S6"]),3) == contract["s6_common"][task][d], "Manuscript S6 mismatch")
                require(int(r["PerformanceCount"]) == c["common"] and int(r["OfflineCount"]) == c["offline_common"], "Wrong shared denominator")
                require(int(r["FixedNModelCount"]) == c["common_fixed_models"], "Wrong shared N subset")
        rankings = read_csv(uds / f"{prefix}profile_rankings.csv")
        weights = {p["priority"]: p["weight_numerators"] for p in config["uds"]["profiles"]}
        for r in rankings:
            row = scores[r["Population"],r["BoundsPolicy"],r["Device"]]
            w = weights[r["Profile"]]
            expected = sum(weight*float(row[f"S{i}"]) for i,weight in enumerate(w,1))/sum(w)
            require(r["Status"] == "scored" and math.isclose(float(r["UDS"]),expected,abs_tol=1e-12), "Weighted score mismatch")
        for r in read_csv(uds / f"{prefix}profile_summary.csv"):
            population = [v for v in rankings if all(v[k] == r[k] for k in ("Profile","BoundsPolicy","Population"))]
            values = {v["Device"]:float(v["UDS"]) for v in population}
            best_score = max(values.values())
            winners = sorted(d for d,score in values.items() if score == best_score)
            require(r["Winner"] == "|".join(winners)
                    and all(int(v["Rank"]) == 1 + sum(s > values[v["Device"]] for s in values.values()) for v in population),
                    "Incorrect selected stack or shared rank")
        decision_rows = read_csv(uds / f"{prefix}sensitivity.csv")
        experiments = Counter(r["Experiment"] for r in decision_rows)
        require(experiments == {"canonical":4,"weight":48,"gate":104,"omit_stack":8*c["candidates"]}, "Incomplete sensitivity grid")
        if task == "classification":
            common_measured = set.intersection(*measured.values())
            scenario_table = read_csv(artifact_root() / "tables/scenario_dependence.csv")
            require(len(scenario_table) == len(members) and {r["Accelerator"] for r in scenario_table} == set(members),
                    "Scenario table cohort differs")
            for result in scenario_table:
                sample = [r for r in details if r["device"] == result["Accelerator"] and r["benchmark_model"] in common_measured]
                latency = median(float(r["latency_cpu"]) / float(r["latency_singlestream"]) for r in sample)
                throughput = median(float(r["throughput_offline"]) / float(r["throughput_cpu"]) for r in sample)
                require(len(sample) == c["measured_common"] and result["SingleStreamSpeedup"] == f"{latency:.2f}"
                        and result["OfflineSpeedup"] == f"{throughput:.2f}", "Scenario medians or display precision differ")
            decision_table = {r["Profile"]:r for r in read_csv(artifact_root() / "tables/classification_profile_decisions.csv")}
            for profile, (winner,score,margin,hits,smallest) in contract["classification_decisions"].items():
                declared = next(r for r in decision_rows if r["Profile"] == profile and r["Experiment"] == "canonical")
                perturb = [r for r in decision_rows if r["Profile"] == profile and r["Experiment"] == "weight"]
                require(declared["Winner"] == winner and round(float(declared["Score"]),6) == score
                        and round(float(declared["Margin"]),6) == margin
                        and sum(int(r["RetainsOriginalWinner"]) for r in perturb) == hits
                        and round(min(float(r["Margin"]) for r in perturb),6) == smallest,
                        f"Classification profile/weight-sensitivity result differs: {profile}")
                published = decision_table[profile]
                require(all(published[k] == declared[k] for k in ("Winner","Score","RunnerUp","RunnerUpScore","Margin"))
                        and int(published["Retained"]) == hits and int(published["Perturbations"]) == len(perturb)
                        and round(float(published["MinimumGap"]),6) == smallest,
                        f"Classification decision table differs: {profile}")
            apple, aries = "Apple M4 ANE (INT8)", "Mobilint-ARIES"
            changed = {(r["Profile"], r["Setting"]): (r["Winner"], round(float(r["Margin"]), 6))
                       for r in decision_rows if r["Experiment"] == "weight" and r["RetainsOriginalWinner"] == "0"}
            require(changed == {
                ("Accuracy-first", "S1 x 0.8"): (apple, .004591),
                ("Accuracy-first", "S2 x 1.2"): (apple, .006429),
                ("Accuracy-first", "S3 x 0.8"): (apple, .000873),
                ("Accuracy-first", "S5 x 0.8"): (apple, .008960),
                ("Accuracy-first", "S6 x 1.2"): (apple, .007657),
                ("Throughput-first", "S2 x 0.8"): (aries, .000877),
                ("Throughput-first", "S5 x 1.2"): (aries, .002795),
                ("Throughput-first", "S6 x 0.8"): (aries, .002128),
            }, "Classification perturbations selected a different winner or margin")
            gates = [r for r in decision_rows if r["Experiment"] == "gate"]
            switches = {(r["Profile"], r["Setting"], r["Winner"]) for r in gates if r["RetainsOriginalWinner"] == "0"}
            expected_switches = {(p, f"{setting},floor={floor}", winner)
                                 for p, setting, winner in (("Accuracy-first", "loss=4,speedup=1.2", apple),
                                                            ("Throughput-first", "loss=6,speedup=0.8", aries))
                                 for floor in (10, 15, 20)}
            require(switches == expected_switches and sum(int(r["RetainsOriginalWinner"]) for r in gates) == 98,
                    "Gate sensitivity result differs")
            exclusions = [r for r in decision_rows if r["Experiment"] == "omit_stack" and r["SupportAndBounds"] == "recomputed"]
            require({(r["Setting"], r["Profile"]) for r in exclusions} ==
                    {(d, p) for d in members for p in weights}, "Incomplete single-stack exclusions")
            eligible = [r for r in exclusions if r["Setting"] != decision_table[r["Profile"]]["Winner"]]
            require(len(eligible) == 20 and sum(int(r["RetainsOriginalWinner"]) for r in eligible) == 17,
                    "Single-stack exclusion retention differs")
            omitted = [r for r in decision_rows if r["Experiment"] == "omit_stack" and r["Setting"] == "NVIDIA Jetson Orin Nano"]
            require(len(omitted) == 8 and all(r["RetainsOriginalWinner"] == "1"
                    and int(r["CommonModels"]) == {"fixed":31,"recomputed":32}[r["SupportAndBounds"]] for r in omitted),
                    "Jetson-removal result or support differs")
            posthoc = read_csv(uds / "posthoc_profile_sensitivity.csv")
            examples = config["sensitivity"]["classification_posthoc_profiles"]
            expected = [(25, 25, apple, "DeepX M1", .744042, .016734, 12),
                        (30, 20, "DeepX M1", apple, .714182, .003359, 7),
                        (35, 15, aries, "DeepX M1", .706727, .005671, 11)]
            require(len(examples) == 3 and len(posthoc) == 39, "Incomplete post hoc sweep")
            for example, (s5, s6, first, second, score, gap, hits) in zip(examples, expected):
                name = example["priority"]
                group = [r for r in posthoc if r["Profile"] == name]
                base = [r for r in group if r["Experiment"] == "canonical"]
                changes = [r for r in group if r["Experiment"] == "weight"]
                require(example["weight_numerators"] == [10, 10, 20, 10, s5, s6]
                        and name == f"Post hoc S5/S6 {s5}/{s6}"
                        and len(base) == 1 and len(changes) == 12
                        and (base[0]["Winner"], base[0]["RunnerUp"]) == (first, second)
                        and round(float(base[0]["Score"]), 6) == score
                        and round(float(base[0]["Margin"]), 6) == gap
                        and sum(int(r["RetainsOriginalWinner"]) for r in changes) == hits,
                        f"Exploratory classification profile result differs: {name}")
    return ["Independent cases, local CPU coverage, model-level S6 ratios and denominators, weighted scores, rankings, and declared and post-hoc sensitivity checks PASS"]


def main() -> int:
    audits = artifact_root() / "audits"
    audits.mkdir(parents=True, exist_ok=True)
    json_path = audits / "verification_results.json"
    md_path = audits / "verification_report.md"
    json_path.unlink(missing_ok=True)
    md_path.unlink(missing_ok=True)
    messages = []
    try:
        data = validate_data_manifest(REPO_ROOT)
        messages.append(f"Input integrity: {data['measurement_files']} files, {data['measurement_rows']} rows PASS")
        messages.append(validate_deployment_sources())
        messages.append(validate_run_manifest())
        messages.extend(validate_components())
        messages.extend(validate_profiles())
        messages.extend(validate_detection_components())
        messages.extend(validate_final_numbers(data))
        messages.extend(validate_figures())
        messages.extend(validate_tables())
        scan = scan_public_tree(REPO_ROOT)
        messages.append(f"Public-tree scan: {scan['files_checked']} files PASS")
    except Exception as exc:
        error = str(exc).replace(str(REPO_ROOT), ".")
        payload = {"status": "FAIL", "checks": messages, "error": error}
        json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        md_path.write_text("# Revision verification\n\nOverall status: **FAIL**\n\n" + error + "\n", encoding="utf-8")
        print(f"AI-MicroBMT artifact verification: FAIL\n  {error}", file=sys.stderr)
        return 1
    payload = {"status": "PASS", "scope": "curated_campaign_reproduction", "measurement_files": data["measurement_files"], "measurement_rows": data["measurement_rows"], "checks": messages}
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    md_path.write_text("# Revision verification\n\nOverall status: **PASS**\n\n" + "\n".join(f"- {m}" for m in messages) + "\n", encoding="utf-8")
    print("AI-MicroBMT artifact verification: PASS (curated INT8 campaign)")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

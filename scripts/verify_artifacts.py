#!/usr/bin/env python3
"""Verify reproduced artifacts against the final manuscript snapshot."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import struct
import sys
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from microbmt_analysis.validation import scan_public_tree, validate_data_manifest  # noqa: E402


class VerificationError(RuntimeError):
    """Raised when an artifact differs from the declared manuscript result."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise VerificationError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def png_dimensions(path: Path) -> tuple[int, int]:
    header = path.read_bytes()[:24]
    require(header[:8] == b"\x89PNG\r\n\x1a\n", f"Not a PNG: {path}")
    return struct.unpack(">II", header[16:24])


def read_csv(path: Path) -> list[dict[str, str]]:
    require(path.is_file(), f"Missing CSV: {path.relative_to(REPO_ROOT)}")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def close(actual: object, expected: object, tolerance: float = 1e-9) -> bool:
    if expected is None:
        return actual is None or str(actual).strip() == "" or pd.isna(actual)
    try:
        return math.isclose(float(actual), float(expected), rel_tol=0.0, abs_tol=tolerance)
    except (TypeError, ValueError):
        return False


def validate_figures(expected: dict[str, object]) -> list[str]:
    messages: list[str] = []
    for figure in expected["figures"]:
        path = REPO_ROOT / figure["artifact"]
        require(path.is_file() and path.stat().st_size > 0, f"Missing Figure: {figure['artifact']}")
        mode = figure["validation"]["mode"]
        if mode == "exact_sha256":
            actual = sha256(path)
            declared = figure["validation"]["enforced_sha256"]
            require(actual == declared, f"{figure['label']}: SHA-256 {actual} != {declared}")
            messages.append(f"{figure['label']}: exact SHA-256 PASS")
        elif mode == "structural_golden_source":
            reference = figure["manuscript_golden_source_reference"]
            dimensions = png_dimensions(path)
            required_dimensions = (reference["width_px"], reference["height_px"])
            require(dimensions == required_dimensions, f"{figure['label']}: dimensions {dimensions} != {required_dimensions}")
            messages.append(f"{figure['label']}: structural/dimension PASS ({dimensions[0]}x{dimensions[1]})")
        else:
            raise VerificationError(f"{figure['label']}: unsupported validation mode {mode!r}")
        for relative in figure.get("golden_data_outputs", []):
            data_path = REPO_ROOT / relative
            require(data_path.is_file() and data_path.stat().st_size > 0, f"{figure['label']}: missing plot-data audit {relative}")

    radar_audit = json.loads((REPO_ROOT / "artifacts" / "audits" / "detection_radar_audit.json").read_text())
    require(radar_audit["offline_fallback_used"] is False, "Detection radar used a forbidden Offline fallback")
    require(len(radar_audit["models"]) == 20, "Detection radar model axis is not the intended 20-model set")
    require(len(radar_audit["devices"]) == 6, "Detection radar target set is not six devices")
    radar_rows = read_csv(REPO_ROOT / "artifacts" / "derived" / "detection_radar" / "detection_radar_plot_data.csv")
    require(len(radar_rows) == 240, f"Detection radar should retain 240 intended scenario/device/model cells, found {len(radar_rows)}")
    for row in radar_rows:
        if row["status"] == "missing_deployment":
            require(row["throughput_original"] == "" and row["throughput_scaled"] == "", "Missing radar data was materialized as a measurement")
            require(float(row["plot_radius"]) == 0.0, "Missing radar data was not mapped to radial origin")
    return messages


def validate_case_table(spec: dict[str, object]) -> str:
    rows = read_csv(REPO_ROOT / spec["artifact"])
    require(len(rows) == len(spec["rows"]), "Classification case table row count mismatch")
    for actual, expected in zip(rows, spec["rows"]):
        require(actual["Accelerator"] == expected["Accelerator"], "Classification case table order/name mismatch")
        for case in ("C1", "C2", "C3", "C4"):
            require(int(actual[case]) == expected[case], f"{actual['Accelerator']} {case} mismatch")
        require(sum(int(actual[case]) for case in ("C1", "C2", "C3", "C4")) == 67, f"{actual['Accelerator']}: case denominator is not 67")
    return "tab:case_breakdown_67: values PASS"


def validate_scenario_table(spec: dict[str, object]) -> str:
    rows = read_csv(REPO_ROOT / spec["artifact"])
    require(len(rows) == len(spec["rows"]), "Scenario table row count mismatch")
    for actual, expected in zip(rows, spec["rows"]):
        require(actual["Accelerator"] == expected["Accelerator"], "Scenario table order/name mismatch")
        for column in ("SingleStreamSpeedup", "OfflineSpeedup"):
            require(f"{float(actual[column]):.1f}" == expected["display"][column], f"{actual['Accelerator']} {column} display rounding mismatch")
    audit = json.loads((REPO_ROOT / "artifacts" / "audits" / "scenario_common_set_audit.json").read_text())
    require(audit["actual_common_model_count"] == 56, "Scenario analysis is not the 56-model strict common set")
    require(audit["manuscript_context_model_count"] == 67, "Scenario manuscript population ambiguity is not explicitly recorded")
    full_by_device = {row["Accelerator"]: row for row in audit["full_precision_results"]}
    for expected in spec["rows"]:
        actual = full_by_device[expected["Accelerator"]]
        require(
            close(actual["MedianSingleStreamSpeedup"], expected["full"]["SingleStreamSpeedup"]),
            f"{expected['Accelerator']} full-precision Single-Stream median mismatch",
        )
        require(
            close(actual["MedianOfflineSpeedup"], expected["full"]["OfflineSpeedup"]),
            f"{expected['Accelerator']} full-precision Offline median mismatch",
        )
    return "tab:scenario_dependence: 56-model values and population ambiguity disclosure PASS"


def validate_winner_table(spec: dict[str, object]) -> str:
    rows = read_csv(REPO_ROOT / spec["artifact"])
    require(len(rows) == len(spec["rows"]), "UDS winner table row count mismatch")
    for actual, expected in zip(rows, spec["rows"]):
        require(actual["Profile"] == expected["Profile"] and actual["Input"] == expected["Input"], "UDS winner profile order mismatch")
        for scope in ("Base", "Extended"):
            require(actual[f"{scope}Winner"] == expected[scope]["Winner"], f"{expected['Profile']} {scope} winner mismatch")
            require(close(actual[f"{scope}Score"], expected[scope]["ScoreFull"]), f"{expected['Profile']} {scope} score mismatch")
            weights = [float(value) for value in actual[f"{scope}Weights"].split("|")]
            require(len(weights) == len(expected[scope]["Weights"]), f"{expected['Profile']} {scope} weight length mismatch")
            require(all(close(a, b) for a, b in zip(weights, expected[scope]["Weights"])), f"{expected['Profile']} {scope} weights mismatch")
            require(math.isclose(sum(weights), 1.0, abs_tol=1e-12), f"{expected['Profile']} {scope} weights do not sum to one")
    return "tab:uds_winner_summary: winners, scores, and weights PASS"


def validate_component_table(spec: dict[str, object]) -> str:
    rows = read_csv(REPO_ROOT / spec["artifact"])
    require(len(rows) == len(spec["rows"]), "UDS component table row count mismatch")
    for actual, expected in zip(rows, spec["rows"]):
        require(actual["Device"] == expected["Device"], "UDS component device order mismatch")
        for index, expected_value in enumerate(expected["full"], start=1):
            require(close(actual[f"S{index}"], expected_value), f"{actual['Device']} S{index} mismatch")
    hardware = {row["device"]: row for row in read_csv(REPO_ROOT / "data" / "metadata" / "hardware.csv")}
    require(hardware["Apple M4 ANE"]["s7_included"] == "false" and hardware["Apple M4 ANE"]["s8_included"] == "false", "Apple M4 ANE metadata exclusion mismatch")
    return "tab:uds_subscores_summary: S1--S8 and N/A policy PASS"


def validate_detection_table(spec: dict[str, object]) -> str:
    rows = read_csv(REPO_ROOT / spec["artifact"])
    require(len(rows) == len(spec["rows"]), "Detection summary row count mismatch")
    for actual, expected in zip(rows, spec["rows"]):
        require(actual["Device"] == expected["Device"], "Detection summary device order mismatch")
        for score in ("S1", "S2", "S4", "S5", "S6"):
            require(close(actual[score], expected["full"][score]), f"{actual['Device']} {score} mismatch")
        for case in ("C1", "C2", "C3", "C4"):
            require(int(actual[case]) == expected["cases"][case], f"{actual['Device']} {case} mismatch")
        require(sum(int(actual[case]) for case in ("C1", "C2", "C3", "C4")) == 20, f"{actual['Device']}: detection cases do not sum to 20")
    return "tab:det_case_summary: components and cases PASS"


def validate_tables(expected: dict[str, object]) -> list[str]:
    by_label = {table["label"]: table for table in expected["tables"]}
    messages = [
        validate_case_table(by_label["tab:case_breakdown_67"]),
        validate_scenario_table(by_label["tab:scenario_dependence"]),
        validate_winner_table(by_label["tab:uds_winner_summary"]),
        validate_component_table(by_label["tab:uds_subscores_summary"]),
        validate_detection_table(by_label["tab:det_case_summary"]),
    ]
    for table in expected["tables"]:
        tex = (REPO_ROOT / table["artifact"]).with_suffix(".tex")
        require(tex.is_file(), f"Missing LaTeX fragment: {tex}")
        content = tex.read_text(encoding="utf-8")
        require(
            content.count("\\begin{tabular}") == 1 and content.count("\\end{tabular}") == 1,
            f"Invalid tabular environment: {tex}",
        )
        require(
            all(token in content for token in ("\\toprule", "\\midrule", "\\bottomrule")),
            f"Incomplete booktabs structure: {tex}",
        )
        alignment_match = re.search(r"\\begin\{tabular\}\{([lcr]+)\}", content)
        require(alignment_match is not None, f"Invalid tabular alignment: {tex}")
        expected_columns = len(alignment_match.group(1))
        for line in content.splitlines():
            if line.rstrip().endswith(r"\\"):
                actual_columns = len(re.findall(r"(?<!\\)&", line)) + 1
                require(
                    actual_columns == expected_columns,
                    f"{tex.name}: row has {actual_columns} columns; expected {expected_columns}",
                )
    winner_tex = (REPO_ROOT / by_label["tab:uds_winner_summary"]["artifact"]).with_suffix(".tex")
    winner_content = winner_tex.read_text(encoding="utf-8")
    require("$w_1$--$w_6$" in winner_content and "$w_1$--$w_8$" in winner_content, "UDS weight headers lost LaTeX subscripts")
    return messages


def main() -> int:
    audit_dir = REPO_ROOT / "artifacts" / "audits"
    audit_dir.mkdir(parents=True, exist_ok=True)
    json_path = audit_dir / "verification_results.json"
    md_path = audit_dir / "verification_report.md"
    # A failed verification must never leave a previous PASS visible. Also avoid
    # scanning failure reports that may quote a now-corrected input violation.
    json_path.unlink(missing_ok=True)
    md_path.unlink(missing_ok=True)
    expected_path = REPO_ROOT / "expected" / "manuscript_values.json"
    messages = []
    try:
        expected = json.loads(expected_path.read_text(encoding="utf-8"))
        data_result = validate_data_manifest(REPO_ROOT)
        messages.append(f"Input manifest: {data_result['measurement_files']} files / {data_result['measurement_rows']} rows PASS")
        messages.extend(validate_figures(expected))
        messages.extend(validate_tables(expected))
        scan_result = scan_public_tree(REPO_ROOT)
        messages.append(f"Public-tree safety scan: {scan_result['files_checked']} files, 0 findings PASS")
    except Exception as exc:
        error = str(exc).replace(str(REPO_ROOT), ".")
        payload = {"status": "FAIL", "checks": messages, "error": error}
        json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        md_path.write_text(
            "# AI-MicroBMT artifact verification\n\nOverall status: **FAIL**\n\n"
            + error + "\n",
            encoding="utf-8",
        )
        print(f"AI-MicroBMT artifact verification: FAIL\n  {error}", file=sys.stderr)
        return 1

    payload = {
        "status": "PASS",
        "manuscript_snapshot": expected["generated_from"],
        "checks": messages,
        "known_manuscript_issue": "Table 5 displays 56-model strict-common-set values; the submitted PDF's Section 4.2.2 (page 9) still discusses them in the context of the 67-model classification suite",
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(
        "# AI-MicroBMT artifact verification\n\n"
        "Overall status: **PASS**\n\n"
        + "\n".join(f"- {message}" for message in messages)
        + "\n\n## Declared manuscript issue\n\n"
        "The scenario-dependence values are reproduced from the 56-model strict common set. "
        "The submitted PDF's Section 4.2.2 (page 9, Table 5 discussion) still refers to the "
        "67-model classification suite; this population ambiguity should be clarified in a manuscript revision.\n",
        encoding="utf-8",
    )
    print("AI-MicroBMT artifact verification: PASS")
    for message in messages:
        print(f"  - {message}")
    print(f"Report: {md_path.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

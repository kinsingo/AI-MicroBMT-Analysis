"""Render six-component tables and decision profiles."""
from __future__ import annotations
from pathlib import Path
from .base_scores import read_rows, write_rows
from .uds import COMPONENTS

class TableError(RuntimeError):
    """A required revised source is missing or inconsistent."""

def _tex_escape(value: object) -> str:
    text = str(value).replace("Apple M4 ANE (INT8)", "Apple M4 ANE")
    for old, new in (("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")):
        text = text.replace(old, new)
    return text

def _write_simple_tex(path: Path, columns: list[str], rows: list[list[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["% Generated from the curated INT8 campaign.",
             r"\begin{tabular}{" + "l" * len(columns) + "}", r"\toprule",
             " & ".join(_tex_escape(c) for c in columns) + r" \\", r"\midrule"]
    lines += [" & ".join(_tex_escape(value) for value in row) + r" \\" for row in rows]
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")

def _display_score(value: object) -> str:
    if value is None or value == "":
        return "--"
    return f"{float(value):.4f}"

def render_components(source: Path, output: Path) -> list[Path]:
    if not source.is_file():
        raise TableError(f"Missing revised score source: {source}")
    rows = read_rows(source)
    if not rows or any(c not in rows[0] for c in COMPONENTS):
        raise TableError(f"Expected final six-component definitions: {source}")
    write_rows(output, rows)
    columns = ["Population", "BoundsPolicy", "Device", *COMPONENTS, "Status"]
    display = [[row[c] for c in columns[:3]] + [f"{float(row[c]):.3f}" if row[c] else "--" for c in COMPONENTS] + [row["Status"]] for row in rows]
    _write_simple_tex(output.with_suffix(".tex"), columns, display)
    return [output, output.with_suffix(".tex")]

def render_profile_decisions(source: Path, table_dir: Path) -> list[Path]:
    """Classification Table 8, with full-precision CSV and display-only rounding."""
    profiles = {r["Profile"]:r for r in read_rows(source / "profile_summary.csv") if r["Population"] == "common"}
    sensitivity = read_rows(source / "sensitivity.csv")
    decisions = []
    for row in sensitivity:
        if row["Experiment"] != "canonical":
            continue
        profile = row["Profile"]
        perturb = [r for r in sensitivity if r["Profile"] == profile and r["Experiment"] == "weight"]
        gaps = [float(r["Margin"]) for r in perturb if r["Margin"]]
        complete = len(gaps) == len(perturb) and bool(perturb)
        decisions.append({"Profile": profile, "Weights": profiles[profile]["Weights"],
                          "Winner": row["Winner"], "Score": row["Score"], "RunnerUp": row["RunnerUp"],
                          "RunnerUpScore": row["RunnerUpScore"], "Margin": row["Margin"],
                          "Retained": sum(int(r["RetainsOriginalWinner"]) for r in perturb) if complete else None,
                          "Perturbations": len(perturb), "MinimumGap": min(gaps) if complete else None})
    csv_path = table_dir / "classification_profile_decisions.csv"
    write_rows(csv_path, decisions)
    numeric = {"Score": 3, "RunnerUpScore": 3, "Margin": 4, "MinimumGap": 6}
    columns = list(decisions[0])
    display = [[f"{float(row[c]):.{numeric[c]}f}" if c in numeric and row[c] not in ("", None)
                else "--" if row[c] in ("", None) else row[c] for c in columns] for row in decisions]
    _write_simple_tex(csv_path.with_suffix(".tex"), columns, display)
    return [csv_path, csv_path.with_suffix(".tex")]

def run(repo_root: Path) -> list[Path]:
    source = repo_root / "artifacts/revision/uds"
    table_dir = repo_root / "artifacts/revision/tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    outputs = render_components(source / "component_scores.csv", table_dir / "uds_subscores_summary.csv")
    outputs += render_components(source / "detection_component_scores.csv", table_dir / "det_subscores_summary.csv")
    profiles = read_rows(source / "profile_summary.csv")
    profile_csv = table_dir / "uds_profile_summary.csv"
    write_rows(profile_csv, profiles)
    columns = ["Population", "BoundsPolicy", "Profile", "Weights", "Winner", "Score", "Status"]
    _write_simple_tex(profile_csv.with_suffix(".tex"), columns,
                      [[r[c] if c != "Score" else _display_score(r[c]) for c in columns] for r in profiles])
    outputs += [profile_csv, profile_csv.with_suffix(".tex")]
    outputs += render_profile_decisions(source, table_dir)
    # Classification emits retained experimental tables into the revision tree.
    for name in ("case_breakdown_67", "scenario_dependence"):
        csv_path = table_dir / f"{name}.csv"
        if csv_path.is_file():
            rows = read_rows(csv_path)
            if rows:
                columns = list(rows[0])
                _write_simple_tex(csv_path.with_suffix(".tex"), columns, [[r[c] for c in columns] for r in rows])
                outputs.append(csv_path.with_suffix(".tex"))
    return outputs

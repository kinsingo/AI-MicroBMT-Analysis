"""Missing evaluations must never become diagnostic zero-score measurements."""
from dataclasses import replace

import pytest
from microbmt_analysis import concurrency as diagnostic

DEVICE = "Mobilint-ARIES"
MODEL = "mobilenetv2_w1_0"


def dataset():
    spec = replace(diagnostic.CLASSIFICATION_SPEC, devices=(DEVICE,), models=(MODEL,))
    single = {(DEVICE, MODEL): {"sample_latency_average": "10", "accuracy": "100", "_source_line": "1"}}
    multi = {(DEVICE, MODEL, n): {"samples_per_second": str(100 * n), "accuracy": "100", "_source_line": str(n)}
             for n in diagnostic.N_LEVELS}
    return spec, single, multi, {}, []


def summary(rows):
    return next(row for row in diagnostic.summarize_devices(rows) if row["task"] == "Classification")


def test_absent_fixed_n_cell_marks_score_unavailable_without_changing_support():
    loaded = dataset()
    del loaded[2][DEVICE, MODEL, 4]
    rows, _ = diagnostic.compute_dataset(loaded)
    absent = next(row for row in rows if row["N"] == 4)
    assert absent["status"] == "not_evaluated_missing_fixed_n"
    assert absent["capped_efficiency"] is absent["s5_contribution"] is None
    result = summary(rows)
    assert result["status"] == "NE" and result["s5"] is None
    assert result["expected_cells"] == 4 and result["measured_cells"] == 3
    assert result["zero_cells"] == 0
    assert diagnostic.summarize_models(rows)[0]["model_s5"] is None
    assert diagnostic.independent_score_recompute(rows)["Classification", DEVICE] is None


def test_absent_baseline_is_not_an_evaluated_failure():
    loaded = dataset()
    loaded[1].clear()
    rows, _ = diagnostic.compute_dataset(loaded)
    assert all(row["status"] == "not_evaluated_missing_single_stream" for row in rows)
    assert summary(rows)["s5"] is None
    assert summary(rows)["zero_cells"] == 0


@pytest.mark.parametrize("failure,value", [("samples_per_second", "nan"), ("samples_per_second", "0"),
                                          ("samples_per_second", ""), ("accuracy", "90")])
def test_present_failed_or_incompatible_cell_is_zero_in_full_denominator(failure, value):
    loaded = dataset()
    loaded[2][DEVICE, MODEL, 4][failure] = value
    rows, _ = diagnostic.compute_dataset(loaded)
    result = summary(rows)
    assert result["status"] == "scored" and result["s5"] == .75
    assert result["expected_cells"] == result["measured_cells"] == 4
    assert result["zero_cells"] == 1
    assert diagnostic.independent_score_recompute(rows)["Classification", DEVICE] == .75


def test_reported_quality_boundary_agrees_in_diagnostic_and_component_score():
    from microbmt_analysis import uds

    loaded = dataset()
    loaded[1][DEVICE, MODEL]["accuracy"] = "55.0"
    loaded[2][DEVICE, MODEL, 2]["accuracy"] = "52.8"  # Exactly four percent lower.
    loaded[2][DEVICE, MODEL, 3]["accuracy"] = "52.7999"
    loaded[2][DEVICE, MODEL, 4]["accuracy"] = "101"
    rows, _ = diagnostic.compute_dataset(loaded)
    scores, _ = uds.score_fixed_n_cells(loaded[1], loaded[2], [DEVICE], {MODEL},
                                        diagnostic.N_LEVELS, diagnostic.PAPER_CONFIG["feasibility_gate"])
    assert scores[DEVICE] == summary(rows)["s5"] == .5


def test_present_failed_baseline_yields_evaluated_zero_not_ne():
    loaded = dataset()
    loaded[1][DEVICE, MODEL]["sample_latency_average"] = "nan"
    rows, _ = diagnostic.compute_dataset(loaded)
    assert summary(rows)["s5"] == 0
    assert summary(rows)["status"] == "scored"
    assert summary(rows)["zero_cells"] == 4


def test_incomplete_matrix_exports_ne_audit_and_stops_before_publication(tmp_path, monkeypatch):
    loaded = dataset()
    del loaded[2][DEVICE, MODEL, 4]
    empty_detection = (replace(diagnostic.DETECTION_SPEC, devices=(), models=()), {}, {}, {}, [])
    monkeypatch.setattr(diagnostic, "load_classification", lambda: loaded)
    monkeypatch.setattr(diagnostic, "load_detection", lambda: empty_detection)
    monkeypatch.setattr(diagnostic, "OUTPUT_DIR", tmp_path / "diagnostics")
    monkeypatch.setattr(diagnostic, "FIGURE_DIR", tmp_path / "figures")
    with pytest.raises(diagnostic.ValidationError, match="not evaluated"):
        diagnostic.main()
    content = (tmp_path / "diagnostics/classification_s5_workload.csv").read_text()
    assert "not_evaluated_missing_fixed_n" in content
    assert not list(tmp_path.rglob("*.pdf"))

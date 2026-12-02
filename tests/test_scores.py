"""Scientific contracts for shared-support and six-component scoring."""
from copy import deepcopy
import math
import pytest
from microbmt_analysis import uds
from microbmt_analysis.base_scores import write_rows
from microbmt_analysis.paper_config import load


def declaration():
    c = deepcopy(load())
    c['uds']['cohort_devices'] = ['A', 'B']
    c['classification']['intended_base_models'] = 3
    c['classification']['fixed_n']['models'] = ['a']
    return c


def example_rows():
    rows = []
    for device, feasible in [('A', {'a', 'b'}), ('B', {'a', 'c'})]:
        for model in ('a', 'b', 'c'):
            rows.append({'task': 'Image Classification', 'device': device,
                         'benchmark_model': model, 'resolution': 224,
                         'feasible': int(model in feasible), 'reason': '' if model in feasible else 'gate_failed',
                         'accuracy': 99.0, 'accuracy_cpu': 100.0,
                         'speedup': 100.0 if model == 'b' and device == 'A' else 2.0 if device == 'A' else 4.0,
                         'throughput_offline': 100.0, 'throughput_cpu': 20.0})
    return rows


def test_common_gate_and_full_suite_coverage_have_distinct_denominators():
    c = declaration()
    components, bounds, membership = uds.aggregate_components(example_rows(), c, {'A': 10, 'B': 20}, {'A': .5, 'B': .5}, {'A': .5, 'B': .5})
    common = [r for r in components if r['Population'] == 'common']
    assert len(common) == 2
    assert all(r['PerformanceCount'] == r['OfflineCount'] == 1 for r in common)
    assert all(r['S1'] == 2 / 3 for r in common)
    assert {r['Model'] for r in membership if r['InCommon']} == {'a'}
    # Conditional comparison with fixed bounds must not silently recompute bounds.
    own = next(r for r in components if r['Device'] == 'A' and r['BoundsPolicy'] == 'conditional')
    shared = next(r for r in components if r['Device'] == 'A' and r['Population'] == 'conditional' and r['BoundsPolicy'] == 'common')
    assert own['S2'] < shared['S2']


def test_missing_offline_measurement_removes_workload_for_every_stack():
    rows = example_rows()
    next(r for r in rows if r['device'] == 'B' and r['benchmark_model'] == 'a')['throughput_offline'] = None
    supports = uds.workload_supports(rows, ['A', 'B'])
    assert supports['common'] == {'a'}
    assert supports['offline'] == set()
    components, _, _ = uds.aggregate_components(rows, declaration(), {'A': 10, 'B': 20}, {'A': .5, 'B': .5}, {'A': .5, 'B': .5})
    common = [r for r in components if r['Population'] == 'common']
    assert all(r['OfflineCount'] == 0 and r['S4'] is None and r['S6'] is None for r in common)


def test_s6_preserves_close_efficiencies_and_audits_conditional_clipping():
    rows = example_rows()
    for row in rows:
        if row['device'] == 'A':
            row['throughput_offline'] = 99.0 if row['benchmark_model'] == 'a' else 201.0
    fixed = {'A': .5, 'B': .5}
    components, _, _ = uds.aggregate_components(rows, declaration(), {'A': 10, 'B': 10}, fixed, fixed)
    result = {(r['Device'], r['Population'], r['BoundsPolicy']): r for r in components}
    assert result['A','common','common']['S6'] == .99
    assert result['B','common','common']['S6'] == 1
    audit = result['A','conditional','common']
    assert (audit['S6ReferenceDevice'], audit['S6Reference'], audit['S6RawRatio'],
            audit['S6ExceededReference'], audit['S6']) == ('B', 10, 1.5, 1, 1)
    own = result['A','conditional','conditional']
    assert (own['S6ReferenceDevice'], own['S6Reference'], own['S6RawRatio'], own['S6ExceededReference']) == ('A', 15, 1, 0)


def test_equal_efficiencies_and_equal_profile_scores_share_first_place():
    rows = example_rows()
    for row in rows:
        row['speedup'] = 2.0
    fixed = {'A': .5, 'B': .5}
    peaks = {'A': 10, 'B': 10}
    config = declaration()
    components, _, _ = uds.aggregate_components(rows, config, peaks, fixed, fixed)
    assert all(r['S6'] == 1 and r['S6ReferenceDevice'] == 'A|B' for r in components)
    ranks, profiles = uds.profile_outputs(components, config, peaks)
    assert all(r['Rank'] == 1 for r in ranks)
    assert all(r['Winner'] == 'A|B' for r in profiles)


@pytest.mark.parametrize('missing', [None, 0, -1, float('nan')])
def test_invalid_peak_suppresses_common_reference_and_cohort_ranking(missing):
    config = declaration()
    peaks, fixed = {'A': 10, 'B': missing}, {'A': .5, 'B': .5}
    components, _, _ = uds.aggregate_components(example_rows(), config, peaks, fixed, fixed)
    assert all(r['S6'] is None and r['S6Reference'] is None and r['S6RawRatio'] is None for r in components)
    ranks, profiles = uds.profile_outputs(components, config, peaks)
    assert all(r['Rank'] is None for r in ranks)
    assert all(r['Winner'] is None for r in profiles)


def test_quality_retention_is_ratio_of_means_not_mean_of_model_scores():
    rows = [{'accuracy_cpu': 10.0, 'accuracy': 9.0}, {'accuracy_cpu': 100.0, 'accuracy': 100.0}]
    expected = 1 - (100 / 110) / 10
    assert math.isclose(uds.quality_retention(rows, 10), expected)
    assert not math.isclose(uds.quality_retention(rows, 10), .5)


def test_evaluated_quality_failure_is_zero_but_unmeasured_cell_is_ne():
    single = {('A', 'm'): {'sample_latency_average': '10', 'accuracy': '100'}}
    multi = {('A', 'm', 2): {'samples_per_second': '200', 'accuracy': '100'},
             ('A', 'm', 4): {'samples_per_second': '400', 'accuracy': '90'}}
    gate = load()['feasibility_gate']
    scores, cells = uds.score_fixed_n_cells(single, multi, ['A'], {'m'}, [2, 4], gate)
    assert scores['A'] == .5
    assert [r['Status'] for r in cells] == ['valid', 'quality_incompatible']
    del multi['A', 'm', 4]
    scores, cells = uds.score_fixed_n_cells(single, multi, ['A'], {'m'}, [2, 4], gate)
    assert scores['A'] is None
    assert cells[-1]['Status'] == 'not_evaluated'
    assert cells[-1]['CappedEfficiency'] is None


def test_peak_uses_published_value_with_vendor_precision_disclosure():
    peaks, metadata = uds.load_peak_metadata(uds.ROOT, ["Apple M4 ANE (INT8)", "NVIDIA Jetson Orin Nano"])
    assert peaks == {"Apple M4 ANE (INT8)": 38, "NVIDIA Jetson Orin Nano": 67}
    assert metadata[0]["ReportedPrecision"] == ""
    assert metadata[1]["Sparsity"] == "sparse"


def test_no_winner_or_per_device_reweighting_when_cohort_incomplete():
    config = declaration()
    config['uds']['final_cohort_confirmed'] = True
    components, _, _ = uds.aggregate_components(example_rows(), config, {'A': 10, 'B': None}, {'A': .5, 'B': .5}, {'A': .5, 'B': .5})
    rankings, summaries = uds.profile_outputs(components, config, {'A': 10, 'B': None})
    assert len(rankings) == 24 and len(summaries) == 12
    assert all(r['UDS'] is None and r['Rank'] is None for r in rankings)
    assert all(r['Winner'] is None and r['Score'] is None for r in summaries)


def test_complete_confirmed_cohort_uses_all_six_weights():
    config = declaration()
    config['uds']['final_cohort_confirmed'] = True
    components, _, _ = uds.aggregate_components(example_rows(), config, {'A': 10, 'B': 20}, {'A': .5, 'B': .8}, {'A': .5, 'B': .8})
    rankings, summaries = uds.profile_outputs(components, config, {'A': 10, 'B': 20})
    first = next(r for r in rankings if r['Population'] == 'common' and r['Profile'] == 'Accuracy-first' and r['Device'] == 'A')
    row = next(r for r in components if r['Population'] == 'common' and r['Device'] == 'A')
    expected = sum(n / 90 * row[c] for n, c in zip([16, 12, 24, 12, 16, 10], uds.COMPONENTS))
    assert math.isclose(first['UDS'], expected)
    assert all(r['Status'] == 'scored' for r in summaries)


def test_declared_four_profiles_have_exact_common_six_component_weights():
    profiles = load()['uds']['profiles']
    assert len(profiles) == 4
    assert all(len(r['weight_numerators']) == 6 and sum(r['weight_numerators']) == r['weight_denominator'] == 90 for r in profiles)


def test_classification_table_uses_inclusive_quality_boundary_and_declared_latency_gate(monkeypatch):
    import pandas as pd
    from microbmt_analysis import classification

    rows = pd.DataFrame([
        (classification.BASELINE_DEVICE, "m", 55.0, 10.0),
        ("A", "m", 52.8, 8.0),
        ("B", "m", 52.8, 9.0),
    ], columns=["accelerator_type", "normalized_model", "accuracy", "sample_latency_average"])
    monkeypatch.setattr(classification, "CASE_TOTAL_MODELS", 1)
    monkeypatch.setattr(classification, "CASE_ANALYSIS_NPUS", ["A", "B"])
    monkeypatch.setitem(classification.PAPER_CONFIG["feasibility_gate"], "theta_speedup", 1.25)
    _, details = classification.compute_feasibility_cases(rows)
    assert dict(zip(details["Accelerator"], details["Case"])) == {"A": "C1", "B": "C2"}

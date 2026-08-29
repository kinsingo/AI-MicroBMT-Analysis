import csv
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def read_rows(relative: str):
    with (ROOT / relative).open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def test_component_scores_are_bounded_and_ane_metadata_is_na() -> None:
    rows = read_rows("artifacts/tables/uds_subscores_summary.csv")
    assert len(rows) == 6
    for row in rows:
        for index in range(1, 9):
            value = row[f"S{index}"]
            if value == "":
                assert row["Device"] == "Apple M4 ANE" and index in (7, 8)
                continue
            assert 0.0 <= float(value) <= 1.0 + 1e-8


def test_all_profile_weights_sum_to_one() -> None:
    rows = read_rows("artifacts/tables/uds_winner_summary.csv")
    assert len(rows) == 8
    for row in rows:
        base = [float(value) for value in row["BaseWeights"].split("|")]
        extended = [float(value) for value in row["ExtendedWeights"].split("|")]
        assert len(base) == 6 and len(extended) == 8
        assert math.isclose(sum(base), 1.0, abs_tol=1e-12)
        assert math.isclose(sum(extended), 1.0, abs_tol=1e-12)
        assert all(math.isclose(extended[i], 0.8 * base[i], abs_tol=1e-12) for i in range(6))
        assert extended[6:] == [0.1, 0.1]


def test_fixed_n_cell_contracts() -> None:
    rows = read_rows("artifacts/derived/concurrency/s6_workload_cells.csv")
    classification = [row for row in rows if row["task"] == "Classification"]
    detection = [row for row in rows if row["task"] == "Object Detection"]
    assert len(classification) == 84
    assert len(detection) == 120
    assert all(row["status"] == "scored" for row in classification)
    assert all(0.0 <= float(row["capped_efficiency"]) <= 1.0 for row in classification)

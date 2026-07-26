"""Unit tests for src/python/real_data_loader.py.

Uses small synthetic fixtures matching the real advertiser export schema
(rather than the actual files in /Users/mari/Documents/M2/datasets/...,
which are machine-local and not part of this repo) so the suite is portable
and doesn't depend on an external path.
"""

import pandas as pd
import pytest

from src.python.real_data_loader import load_real_dataset


def _make_raw_csv(
    tmp_path,
    n_control=3,
    n_treated=2,
    n_excluded=1,
    n_weeks=10,
    test_period_weeks=2,
    imputed_geo_week=None,
    negative_geo_week=None,
    scenario_bucket="Holdout",
    filename="fixture.csv",
):
    """Build a minimal raw CSV with the real-data schema's REQUIRED_COLUMNS.

    Geos are named t0..t{n_treated-1} (treated), c0..c{n_control-1} (control),
    x0..x{n_excluded-1} (excluded/buffer). Weekly dates starting 2024-01-01.
    The last `test_period_weeks` weeks are the in-test period.
    """
    dates = pd.date_range("2024-01-01", periods=n_weeks, freq="7D")
    test_start_date = dates[-test_period_weeks]
    test_end_date = dates[-1]

    geos = []
    for i in range(n_treated):
        geos.append((f"t{i}", 1, 0))
    for i in range(n_control):
        geos.append((f"c{i}", 0, 1))
    for i in range(n_excluded):
        geos.append((f"x{i}", 0, 0))

    rows = []
    for geo_id, is_treated, is_control in geos:
        for week_idx, d in enumerate(dates):
            kpi_value = 100.0
            imputed = 0
            if imputed_geo_week == (geo_id, week_idx):
                kpi_value = 0.0
                imputed = 1
            if negative_geo_week == (geo_id, week_idx):
                kpi_value = -5.0
            rows.append({
                "client_id": "client_test", "test_id": "1", "cell_id": "1",
                "channel": "Adwords || test", "test_type": scenario_bucket,
                "geo_id": geo_id, "geo_name": f"Geo {geo_id}",
                "date": d.strftime("%Y-%m-%d"), "kpi_value": kpi_value,
                "kpi_metric_type": "Conversion", "kpi_conversion_type_label": "ALL",
                "test_period_indicator": int(d >= test_start_date),
                "test_geo_indicator": is_treated, "control_geo_indicator": is_control,
                "test_start_date": test_start_date.strftime("%Y-%m-%d"),
                "test_end_date": test_end_date.strftime("%Y-%m-%d"),
                "kpi_row_imputed": imputed,
            })

    df = pd.DataFrame(rows)
    path = tmp_path / filename
    df.to_csv(path, index=False)
    return path, dates, test_start_date, test_end_date


def test_geo_counts_and_scenario_bucket(tmp_path):
    path, *_ = _make_raw_csv(tmp_path, n_control=3, n_treated=2, n_excluded=1, scenario_bucket="Scale")
    panel_df, meta = load_real_dataset(str(path), write_prepared=False)

    assert meta.n_geos_treated == 2
    assert meta.n_geos_control == 3
    assert meta.n_geos_excluded == 1
    assert meta.scenario_bucket == "Scale"
    assert meta.period_indicator_mismatches == 0
    assert meta.warnings == []


def test_excluded_geos_dropped_from_panel(tmp_path):
    path, *_ = _make_raw_csv(tmp_path, n_control=3, n_treated=2, n_excluded=2)
    panel_df, meta = load_real_dataset(str(path), write_prepared=False)

    assert set(meta.excluded_units) == {"x0", "x1"}
    assert not panel_df["geo"].isin(meta.excluded_units).any(), (
        "excluded geos must not appear in the modeling panel"
    )
    assert set(panel_df["geo"].unique()) == set(meta.treated_units) | set(meta.control_units)


def test_date_idx_is_1_indexed_rank_of_sorted_dates(tmp_path):
    path, dates, *_ = _make_raw_csv(tmp_path, n_weeks=8)
    panel_df, meta = load_real_dataset(str(path), write_prepared=False)

    assert meta.n_periods == 8
    per_date_idx = panel_df.drop_duplicates("date").sort_values("date_idx")
    assert list(per_date_idx["date_idx"]) == list(range(1, 9))
    # date_idx must be monotonic with the real calendar date
    assert per_date_idx["date"].is_monotonic_increasing


def test_treatment_window_matches_test_period_indicator(tmp_path):
    path, dates, *_ = _make_raw_csv(tmp_path, n_weeks=10, test_period_weeks=3)
    panel_df, meta = load_real_dataset(str(path), write_prepared=False)

    assert meta.treatment_start == 8  # weeks 8,9,10 are in-test (1-indexed)
    assert meta.treatment_end == 10


def test_period_indicator_mismatch_is_detected(tmp_path):
    path, dates, test_start_date, test_end_date = _make_raw_csv(tmp_path, n_weeks=10, test_period_weeks=2)
    raw = pd.read_csv(path)
    # Corrupt one row: mark a pre-period row as if it were in-test.
    pre_period_rows = raw[raw["test_period_indicator"] == 0].index
    raw.loc[pre_period_rows[0], "test_period_indicator"] = 1
    raw.to_csv(path, index=False)

    panel_df, meta = load_real_dataset(str(path), write_prepared=False)
    assert meta.period_indicator_mismatches > 0
    assert any("test_period_indicator" in w for w in meta.warnings)


def test_inverted_treated_control_ratio(tmp_path):
    """Real file 10 (client10226) has 56 treated vs only 9 control -- confirm
    the loader doesn't assume treated << control."""
    path, *_ = _make_raw_csv(tmp_path, n_control=2, n_treated=6, n_excluded=0)
    panel_df, meta = load_real_dataset(str(path), write_prepared=False)

    assert meta.n_geos_treated == 6
    assert meta.n_geos_control == 2
    assert len(panel_df) == (6 + 2) * meta.n_periods


def test_imputed_and_negative_rows_surfaced_as_diagnostics(tmp_path):
    path, dates, *_ = _make_raw_csv(
        tmp_path, n_weeks=10,
        imputed_geo_week=("c0", 0),
        negative_geo_week=("t0", 1),
    )
    panel_df, meta = load_real_dataset(str(path), write_prepared=False)

    assert meta.imputed_row_pct > 0
    assert meta.negative_kpi_row_count == 1
    # Imputed rows are kept in the modeling panel, not filtered out (user-confirmed default).
    assert len(panel_df) == (2 + 3) * meta.n_periods


def test_dual_treated_and_control_flag_raises(tmp_path):
    path, *_ = _make_raw_csv(tmp_path)
    raw = pd.read_csv(path)
    raw.loc[raw["geo_id"] == "t0", "control_geo_indicator"] = 1  # now both flags = 1
    raw.to_csv(path, index=False)

    with pytest.raises(ValueError, match="both treated and control"):
        load_real_dataset(str(path), write_prepared=False)


def test_missing_required_column_raises(tmp_path):
    path, *_ = _make_raw_csv(tmp_path)
    raw = pd.read_csv(path)
    raw = raw.drop(columns=["kpi_row_imputed"])
    raw.to_csv(path, index=False)

    with pytest.raises(ValueError, match="missing required columns"):
        load_real_dataset(str(path), write_prepared=False)


def test_prepared_csv_written_with_expected_columns(tmp_path):
    path, *_ = _make_raw_csv(tmp_path, n_control=3, n_treated=2, n_excluded=1, filename="prep_test.csv")
    prepared_dir = tmp_path / "prepared_out"
    panel_df, meta = load_real_dataset(str(path), write_prepared=True, prepared_dir=prepared_dir)

    out_path = prepared_dir / "prep_test.csv"
    assert out_path.exists()
    prepared = pd.read_csv(out_path)

    for col in ["geo", "excluded_geo", "treatment_start_idx", "treatment_end_idx"]:
        assert col in prepared.columns, f"prepared CSV missing '{col}'"

    # All original rows retained (including excluded geos, just flagged).
    assert len(prepared) == len(pd.read_csv(path))
    assert prepared.loc[prepared["geo"] == "x0", "excluded_geo"].all()
    assert not prepared.loc[prepared["geo"] == "t0", "excluded_geo"].any()
    assert (prepared["treatment_start_idx"] == meta.treatment_start).all()
    assert (prepared["treatment_end_idx"] == meta.treatment_end).all()

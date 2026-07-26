#!/usr/bin/env python3
"""
Loader for real advertiser geo-lift test exports (ENSEMBLE_ROADMAP.md's
real-data phase — see geo_model_selection.MD's "Real-data walkthrough"
section for the full write-up of assumptions this module encodes).

Source files (not committed — see data/real_prepared/README or CLAUDE.md)
all share one 42-column export schema: one row per (geo, week), with static
per-geo `test_geo_indicator`/`control_geo_indicator` flags, a static
per-file `test_type` (Holdout/Scale/Activation), and `test_start_date`/
`test_end_date`/`test_period_indicator` describing the test window.

This loader does NOT invent a synthetic anchor date or integer index the
way `data_converters.py`'s synthetic-study converters do (`panel_dgp.py`
generates integer 1-indexed dates that don't correspond to any real
calendar) -- real files already carry genuine calendar dates, so `date_idx`
here is simply a rank over each file's own sorted unique dates.

Canonical join key is `geo_id` (renamed to `geo`), not `geo_name`: geo names
contain commas/punctuation (e.g. "Portland-Auburn,ME") that risk CSV-quoting
bugs in the R subprocess path and get silently mangled by
`run_causalimpact.R`'s `make.names()` column-name sanitization.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PREPARED_DIR = REPO_ROOT / "data" / "real_prepared"

REQUIRED_COLUMNS = [
    "client_id", "test_id", "cell_id", "channel", "test_type",
    "geo_id", "geo_name", "date", "kpi_value",
    "kpi_metric_type", "kpi_conversion_type_label",
    "test_period_indicator", "test_geo_indicator", "control_geo_indicator",
    "test_start_date", "test_end_date", "kpi_row_imputed",
]


@dataclass
class RealDataMeta:
    """Metadata describing one loaded real-data file."""
    source_file: str
    client_id: str
    test_id: str
    cell_id: str
    channel: str
    kpi_metric_type: str
    kpi_conversion_type_label: str
    scenario_bucket: str  # from test_type: Holdout / Scale / Activation
    treated_units: list  # geo_id strings
    control_units: list  # geo_id strings
    excluded_units: list  # geo_id strings (test_geo_indicator=0 AND control_geo_indicator=0)
    geo_name_map: dict  # geo_id -> geo_name, display only
    treatment_start: int  # date_idx of first in-test-period date
    treatment_end: int  # date_idx of last in-test-period date
    n_periods: int  # total unique dates in the panel
    n_weeks: int  # == n_periods for these weekly-cadence files; named for seasonality config lookups
    date_range: tuple  # (min date, max date) as ISO strings
    n_geos_treated: int
    n_geos_control: int
    n_geos_excluded: int
    imputed_row_pct: float
    negative_kpi_row_count: int
    period_indicator_mismatches: int  # count of rows where test_period_indicator disagrees with [test_start_date, test_end_date]
    warnings: list = field(default_factory=list)


def _assert_static_per_geo(df: pd.DataFrame, col: str) -> None:
    n_values_per_geo = df.groupby("geo_id")[col].nunique()
    bad = n_values_per_geo[n_values_per_geo > 1]
    if len(bad):
        raise ValueError(
            f"Expected '{col}' to be constant per geo, but {len(bad)} geo(s) "
            f"have multiple values (e.g. geo_id={bad.index[0]!r})"
        )


def _assert_static_per_file(df: pd.DataFrame, col: str) -> str:
    values = df[col].dropna().unique()
    if len(values) != 1:
        raise ValueError(f"Expected '{col}' to be constant across the file, found {values!r}")
    return values[0]


def load_real_dataset(
    csv_path: str,
    write_prepared: bool = True,
    prepared_dir: Path = DEFAULT_PREPARED_DIR,
) -> tuple[pd.DataFrame, RealDataMeta]:
    """Load one raw advertiser CSV export into (panel_df, meta).

    panel_df: canonical long shape for modeling -- geo, date, date_idx, Y,
    treated -- with excluded (test_geo_indicator=0 AND control_geo_indicator=0)
    geos dropped entirely (ENSEMBLE_ROADMAP.md Decision Log, user-confirmed).

    Also writes a "prepared" CSV to `prepared_dir` (all original rows kept,
    including excluded geos which are flagged via `excluded_geo` rather than
    dropped, plus new `geo`/`date_idx`/`treatment_start_idx`/`treatment_end_idx`
    columns) so these derived values can be inspected/tested independently
    of this loader or any notebook code.
    """
    raw = pd.read_csv(csv_path, dtype={"geo_id": str})
    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"{csv_path}: missing required columns {missing}")

    warnings = []

    _assert_static_per_geo(raw, "test_geo_indicator")
    _assert_static_per_geo(raw, "control_geo_indicator")
    both_flagged = raw.groupby("geo_id").first()
    dual = both_flagged[(both_flagged["test_geo_indicator"] == 1) & (both_flagged["control_geo_indicator"] == 1)]
    if len(dual):
        raise ValueError(f"{csv_path}: geo(s) {list(dual.index)} flagged as both treated and control")

    scenario_bucket = _assert_static_per_file(raw, "test_type")
    client_id = _assert_static_per_file(raw, "client_id")
    test_id = str(_assert_static_per_file(raw, "test_id"))
    cell_id = str(_assert_static_per_file(raw, "cell_id"))
    channel = _assert_static_per_file(raw, "channel")
    kpi_metric_type = _assert_static_per_file(raw, "kpi_metric_type")
    kpi_conversion_type_label = _assert_static_per_file(raw, "kpi_conversion_type_label")
    test_start_date = pd.Timestamp(_assert_static_per_file(raw, "test_start_date"))
    test_end_date = pd.Timestamp(_assert_static_per_file(raw, "test_end_date"))

    raw = raw.copy()
    raw["date"] = pd.to_datetime(raw["date"])

    geo_meta = raw.groupby("geo_id").first()
    treated_units = sorted(geo_meta.index[geo_meta["test_geo_indicator"] == 1].tolist())
    control_units = sorted(geo_meta.index[geo_meta["control_geo_indicator"] == 1].tolist())
    excluded_units = sorted(
        geo_meta.index[(geo_meta["test_geo_indicator"] == 0) & (geo_meta["control_geo_indicator"] == 0)].tolist()
    )
    geo_name_map = geo_meta["geo_name"].to_dict()

    # date_idx: 1-indexed rank over this file's own sorted unique dates --
    # no synthetic anchor date, these are real calendar dates already.
    unique_dates = np.sort(raw["date"].unique())
    date_idx_map = {d: i + 1 for i, d in enumerate(unique_dates)}
    raw["date_idx"] = raw["date"].map(date_idx_map)

    # test_period_indicator should be constant across geos for a given date
    # (it's a test-window flag, not geo-specific) -- verify, don't assume.
    period_by_date = raw.groupby("date")["test_period_indicator"].nunique()
    inconsistent_dates = period_by_date[period_by_date > 1]
    if len(inconsistent_dates):
        warnings.append(
            f"test_period_indicator is inconsistent across geos on {len(inconsistent_dates)} date(s)"
        )

    # Treatment window from test_period_indicator (authoritative for the
    # integer period indices GeoLift/CausalImpact need), cross-checked
    # against test_start_date/test_end_date (assumption 8) rather than
    # trusting either source blindly.
    in_period = raw[raw["test_period_indicator"] == 1]
    if in_period.empty:
        raise ValueError(f"{csv_path}: no rows with test_period_indicator=1")
    treatment_start = int(in_period["date_idx"].min())
    treatment_end = int(in_period["date_idx"].max())

    expected_in_window = raw["date"].between(test_start_date, test_end_date)
    actual_in_window = raw["test_period_indicator"] == 1
    mismatches = int((expected_in_window != actual_in_window).sum())
    if mismatches:
        warnings.append(
            f"{mismatches} row(s) where test_period_indicator disagrees with "
            f"date in [{test_start_date.date()}, {test_end_date.date()}]"
        )

    imputed_row_pct = float(raw["kpi_row_imputed"].mean() * 100)
    negative_kpi_row_count = int((raw["kpi_value"] < 0).sum())

    meta = RealDataMeta(
        source_file=Path(csv_path).name,
        client_id=str(client_id), test_id=test_id, cell_id=cell_id,
        channel=channel, kpi_metric_type=kpi_metric_type,
        kpi_conversion_type_label=kpi_conversion_type_label,
        scenario_bucket=scenario_bucket,
        treated_units=treated_units, control_units=control_units,
        excluded_units=excluded_units, geo_name_map=geo_name_map,
        treatment_start=treatment_start, treatment_end=treatment_end,
        n_periods=len(unique_dates), n_weeks=len(unique_dates),
        date_range=(str(unique_dates.min())[:10], str(unique_dates.max())[:10]),
        n_geos_treated=len(treated_units), n_geos_control=len(control_units),
        n_geos_excluded=len(excluded_units),
        imputed_row_pct=imputed_row_pct,
        negative_kpi_row_count=negative_kpi_row_count,
        period_indicator_mismatches=mismatches,
        warnings=warnings,
    )

    # Canonical panel for modeling: excluded geos dropped entirely.
    modeled = raw[raw["geo_id"].isin(treated_units + control_units)].copy()
    panel_df = pd.DataFrame({
        "geo": modeled["geo_id"].values,
        "date": modeled["date"].values,
        "date_idx": modeled["date_idx"].values,
        "Y": modeled["kpi_value"].values,
        "treated": modeled["geo_id"].isin(treated_units).values,
    }).sort_values(["date_idx", "geo"]).reset_index(drop=True)

    if write_prepared:
        prepared_dir = Path(prepared_dir)
        prepared_dir.mkdir(parents=True, exist_ok=True)
        prepared = raw.copy()
        prepared["geo"] = prepared["geo_id"]
        prepared["excluded_geo"] = prepared["geo_id"].isin(excluded_units)
        prepared["treatment_start_idx"] = treatment_start
        prepared["treatment_end_idx"] = treatment_end
        prepared.to_csv(prepared_dir / Path(csv_path).name, index=False)

    return panel_df, meta

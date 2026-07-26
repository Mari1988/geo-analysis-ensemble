#!/usr/bin/env python3
"""
Data format converters for real advertiser panels (output of
`real_data_loader.load_real_dataset`) into each tool's required shape.

Unlike `data_converters.py`'s synthetic-study converters, these do not
manufacture a fake calendar date from an integer index -- real panels
already carry genuine calendar dates (`real_data_loader.py`'s `date` /
`date_idx` columns), so conversion is just renaming/reshaping.

`to_panel_regression_format_real` is not defined here: the canonical real
panel (geo, date_idx, Y, treated) already matches what
`data_converters.to_panel_regression_format` expects once `date_idx` is
passed as `date` -- see geo_model_selection.MD's real-data section.
"""

import pandas as pd


def to_geolift_format_real(panel_df: pd.DataFrame) -> pd.DataFrame:
    """Convert to GeoLift format: location, date ("yyyy-mm-dd" string), Y."""
    gl_df = panel_df[["geo", "date", "Y"]].copy()
    gl_df = gl_df.rename(columns={"geo": "location"})
    gl_df["date"] = pd.to_datetime(gl_df["date"]).dt.strftime("%Y-%m-%d")
    return gl_df


def to_causalimpact_format_real(panel_df: pd.DataFrame) -> pd.DataFrame:
    """Convert to CausalImpact format: geo, date, Y (matches run_causalimpact.R directly)."""
    return panel_df[["geo", "date", "Y"]].copy()


def to_google_mm_format_real(
    panel_df: pd.DataFrame,
    treated_units: list[str],
    treatment_start: int,
) -> pd.DataFrame:
    """Convert to Google matched_markets TBR format.

    TBR.fit() expects: date (datetime64), geo, response, period, group, cost.
    group: 1=control, 2=treatment. period: 0=pre, 1=test.
    """
    mm_df = panel_df[["geo", "date", "date_idx", "Y"]].copy()
    mm_df = mm_df.rename(columns={"Y": "response"})
    mm_df["date"] = pd.to_datetime(mm_df["date"])
    mm_df["period"] = (mm_df["date_idx"] >= treatment_start).astype(int)
    mm_df["group"] = mm_df["geo"].apply(lambda g: 2 if g in treated_units else 1)
    mm_df["cost"] = 0.0

    # Encode geo as integers (TBR accepts str or int) -- geo_id is already a
    # stable string key, but TBR's own examples use ints, so re-encode for safety.
    geo_map = {g: i + 1 for i, g in enumerate(sorted(panel_df["geo"].unique()))}
    mm_df["geo"] = mm_df["geo"].map(geo_map)

    return mm_df[["date", "geo", "response", "period", "group", "cost"]]

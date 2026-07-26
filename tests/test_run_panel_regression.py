"""Unit tests for the PanelRegression wrapper."""

import numpy as np
import pandas as pd
import pytest

from src.python.data_converters import to_panel_regression_format
from src.python.run_panel_regression import run_panel_regression

TRUE_EFFECT = 300.0

TEST_CONFIG = {
    "formula": "Y ~ C(geo) + C(date) + treatment",
    "unit_fe_variable": "geo",
    "time_fe_variable": "date",
    "fe_method": "dummies",
    "posteriors": ["ols", "bayes"],
    "inference": {"hdi_prob": 0.95, "alpha": 0.05},
    "sampler": {"chains": 2, "draws": 300, "warmup": 300, "target_accept": 0.90},
    "convergence": {"rhat_pass": 1.01, "rhat_rerun": 1.05, "ess_bulk_min": 400, "ess_tail_min": 200},
    "retry": {"max_retries": 1, "rerun_draws_multiplier": 2, "rerun_target_accept": 0.99},
}


def _make_panel(seed: int = 0, n_geos: int = 4, n_days: int = 20) -> tuple[pd.DataFrame, list[str]]:
    """Small panel with 1 treated geo and a known injected level-shift.

    Baseline is realistic-sales-scale (thousands), not near-unit, so that a
    Bayesian fit that skips standardization (and gets shrunk toward zero by
    CausalPy's Normal(0, 50)/HalfNormal(1) default priors) actually fails
    this test instead of passing by coincidence.
    """
    rng = np.random.default_rng(seed)
    treated_units = ["geo_0"]
    treatment_start = n_days // 2
    rows = []
    for i in range(n_geos):
        geo = f"geo_{i}"
        baseline = 1000.0 + 100.0 * i
        for t in range(1, n_days + 1):
            y = baseline + 2.0 * t + rng.normal(0, 5.0)
            if geo in treated_units and t >= treatment_start:
                y += TRUE_EFFECT
            rows.append({"geo": geo, "date": t, "Y": y})
    return pd.DataFrame(rows), treated_units, treatment_start


def test_run_panel_regression_schema_and_recovery():
    df, treated_units, treatment_start = _make_panel()
    panel_df = to_panel_regression_format(df, treated_units, treatment_start=treatment_start)

    results = run_panel_regression(panel_df, config=TEST_CONFIG, iteration=1)

    assert len(results) == 2
    posterior_types = {r.posterior_type for r in results}
    assert posterior_types == {"ols", "bayes"}

    for r in results:
        assert not np.isnan(r.att_level)
        assert not np.isnan(r.ci_lower_level)
        assert not np.isnan(r.ci_upper_level)
        assert r.ci_lower_level <= r.att_level <= r.ci_upper_level
        assert abs(r.att_level - TRUE_EFFECT) < 60.0


DEMEANED_CONFIG = {
    **TEST_CONFIG,
    "formula": "Y ~ treatment",
    "fe_method": "demeaned",
    "posteriors": ["ols"],
}


def test_demeaned_matches_dummies_after_df_correction():
    """fe_method="demeaned" (real-data config, ENSEMBLE_ROADMAP.md) must
    recover the same point estimate as "dummies" for a balanced panel, and
    -- the actual point of the manual df_resid correction in
    run_panel_regression.py's _run_ols -- the same standard error/CI/p-value
    too, not just a similar one. Without the correction, statsmodels' own
    df_resid on the demeaned design matrix (which only has an intercept +
    treatment column) doesn't account for the fixed effects' degrees of
    freedom, making SEs anti-conservative.
    """
    df, treated_units, treatment_start = _make_panel(n_geos=6, n_days=30)
    panel_df = to_panel_regression_format(df, treated_units, treatment_start=treatment_start)

    dummies_config = {**TEST_CONFIG, "posteriors": ["ols"]}
    dummies_result = run_panel_regression(panel_df, config=dummies_config, iteration=1)[0]
    demeaned_result = run_panel_regression(panel_df, config=DEMEANED_CONFIG, iteration=1)[0]

    assert demeaned_result.att_level == pytest.approx(dummies_result.att_level, rel=1e-6)
    assert demeaned_result.ci_lower_level == pytest.approx(dummies_result.ci_lower_level, rel=1e-4)
    assert demeaned_result.ci_upper_level == pytest.approx(dummies_result.ci_upper_level, rel=1e-4)
    assert demeaned_result.p_value == pytest.approx(dummies_result.p_value, rel=1e-3)


def test_demeaned_scales_to_large_panel():
    """Real files run up to ~210 geos x 131 weeks; "dummies" mode's
    O(n_geos + n_dates) dummy columns should not be required to get a
    result at that scale -- confirms "demeaned" runs and recovers the
    effect on a panel too large to comfortably dummy-expand in this test.
    """
    df, treated_units, treatment_start = _make_panel(n_geos=200, n_days=120)
    panel_df = to_panel_regression_format(df, treated_units, treatment_start=treatment_start)

    result = run_panel_regression(panel_df, config=DEMEANED_CONFIG, iteration=1)[0]

    assert not np.isnan(result.att_level)
    assert result.ci_lower_level <= result.att_level <= result.ci_upper_level
    assert abs(result.att_level - TRUE_EFFECT) < 60.0
    assert result.runtime_seconds < 5.0


if __name__ == "__main__":
    test_run_panel_regression_schema_and_recovery()
    test_demeaned_matches_dummies_after_df_correction()
    test_demeaned_scales_to_large_panel()
    print("All tests passed.")

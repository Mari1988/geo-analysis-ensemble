"""Unit tests for the PanelRegression wrapper."""

import numpy as np
import pandas as pd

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


if __name__ == "__main__":
    test_run_panel_regression_schema_and_recovery()
    print("All tests passed.")

"""Unit tests for src/python/assumption_diagnostics.py.

A1-A4 expectations are derived from panel_dgp.py's actual DGP mechanics, not
asserted blind:

- A1 (textbook): parallel trends holds by construction in both level and log
  scale -> no violation either way.
- A2 (5x outlier baseline): the DGP is multiplicative (Y = baseline * trend *
  season * exp(noise)), so inflating the treated geo's baseline scales its
  absolute trend slope in raw Y without touching anything in log-space. The
  parallel-trends test should flag a violation in levels but not in logs --
  the concrete case behind the DiD remediation menu's "trends parallel in
  logs but not levels -> refit on log-transformed outcome" row.
- A3 (9 controls): DiD does no donor weighting, so a small donor pool doesn't
  trip its own assumption -> no violation.
- A4 (30-day pre-period): still no violation, but the interaction term's
  standard error should be visibly larger than A1's -- less pre-period data
  means less power to detect a real divergence, not a false positive.
- Residual diagnostics: the DGP bakes AR(1) noise (rho=0.30) into every geo,
  so the (per-geo-averaged) Durbin-Watson statistic should sit noticeably
  below 2 on all four scenarios -- a structural DGP property, not a
  scenario-specific failure.
- Anticipation effect: the DGP has no anticipation mechanism, so the test
  should not flag anticipation on any of the four scenarios (true-negative
  check).

A synthetic fixture with a hand-injected pre-trend divergence additionally
confirms the parallel-trends test has power to catch a real violation --
without it, the A1-A4 suite alone would only prove the test doesn't cry wolf.

Note on inference: `did_parallel_trends_test`'s p-value/violation flag comes
from a placebo permutation test, not the pre-trend regression's own
asymptotic (cluster-robust) p-value. An earlier version of this module used
the asymptotic p-value directly and was empirically miscalibrated -- a
33-50% false-positive rate at a nominal 5% level across repeated clean (A1)
draws, because these panels always have exactly one treated cluster (the
well-documented "few treated clusters" problem for cluster-robust DiD
inference). The permutation approach (mirroring GeoLift's own placebo/
conformal p-value elsewhere in this codebase) is well-calibrated in the same
repeated-draw check (see the module docstring in assumption_diagnostics.py).
"""

import numpy as np
import pandas as pd

from src.python.assumption_diagnostics import (
    did_anticipation_effect_test,
    did_parallel_trends_test,
    did_residual_diagnostics,
)
from src.python.panel_dgp import generate_scenario_panel


def _load(scenario_id: str):
    df, meta = generate_scenario_panel(scenario_id, effect_pct=0.075, seed=1)
    return df, meta["treated_units"], meta["treatment_start"]


def test_parallel_trends_passes_on_a1_in_both_transforms():
    df, treated_units, treatment_start = _load("A1")
    for transform in ("level", "log"):
        result = did_parallel_trends_test(df, treated_units, treatment_start, outcome_transform=transform)
        assert not result.violation, f"A1 should not flag a parallel-trends violation ({transform})"
        assert result.p_value > 0.05


def test_parallel_trends_flags_a2_in_levels_but_not_logs():
    df, treated_units, treatment_start = _load("A2")

    level_result = did_parallel_trends_test(df, treated_units, treatment_start, outcome_transform="level")
    log_result = did_parallel_trends_test(df, treated_units, treatment_start, outcome_transform="log")

    assert level_result.violation, "A2's outlier baseline should show a spurious trend divergence in levels"
    assert not log_result.violation, "A2 should be clean in log scale -- the DGP is multiplicative"


def test_parallel_trends_passes_on_a3_small_donor_pool():
    df, treated_units, treatment_start = _load("A3")
    result = did_parallel_trends_test(df, treated_units, treatment_start)
    assert not result.violation, "DiD does no donor weighting, so a small donor pool shouldn't trip parallel trends"
    # A3 has only 9 controls, so the placebo permutation test's minimum
    # achievable p-value is 1/10 = 0.10 -- structurally above alpha=0.05.
    # This mirrors GeoLift's own documented conformal "resolution floor"
    # (ENSEMBLE_ROADMAP.md's Assumptions Log): this diagnostic can never
    # flag a violation on A3 regardless of the true divergence size.
    assert result.resolution_floor > result.alpha


def test_parallel_trends_passes_but_lower_power_on_a4():
    df_a1, treated_a1, start_a1 = _load("A1")
    df_a4, treated_a4, start_a4 = _load("A4")

    result_a1 = did_parallel_trends_test(df_a1, treated_a1, start_a1)
    result_a4 = did_parallel_trends_test(df_a4, treated_a4, start_a4)

    assert not result_a4.violation
    assert result_a4.interaction_se > result_a1.interaction_se, (
        "A4's shorter pre-period should widen the interaction term's SE relative to A1"
    )


def test_residual_autocorrelation_detected_across_scenarios():
    for scenario_id in ("A1", "A2", "A3", "A4"):
        df, treated_units, treatment_start = _load(scenario_id)
        result = did_residual_diagnostics(df, treated_units, treatment_start)
        assert result.durbin_watson < 1.9, (
            f"{scenario_id}: DGP bakes in AR(1) noise (rho=0.30), so DW should sit below 2"
        )


def test_anticipation_effect_null_on_all_scenarios():
    for scenario_id in ("A1", "A2", "A3", "A4"):
        df, treated_units, treatment_start = _load(scenario_id)
        result = did_anticipation_effect_test(df, treated_units, treatment_start)
        assert not result.anticipation_detected, (
            f"{scenario_id}: DGP has no anticipation mechanism, this should be a true negative"
        )


def _make_broken_pretrend_panel(seed: int = 0, n_geos: int = 41, n_days: int = 60) -> tuple[pd.DataFrame, list[str], int]:
    """Panel with a deliberately injected linear pre-trend divergence on the treated geo.

    Confirms the parallel-trends test has power to catch a real violation --
    the A1-A4 scenarios above are all "clean" DGP draws (except A2's specific
    level-vs-log case), so on their own they'd only prove the test doesn't
    cry wolf, not that it can actually detect a problem. Uses 40 control
    geos (rather than test_run_diff_in_diff.py's usual handful) so the
    placebo permutation's resolution floor (1/41 ~= 0.024) sits comfortably
    below alpha=0.05 -- with too few controls the test could structurally
    never reach significance regardless of how large the injected effect is
    (see the A3 resolution-floor test above).
    """
    rng = np.random.default_rng(seed)
    treated_units = ["geo_0"]
    treatment_start = n_days // 2
    rows = []
    for i in range(n_geos):
        geo = f"geo_{i}"
        baseline = 1000.0
        for t in range(1, n_days + 1):
            y = baseline + rng.normal(0, 5.0)
            if geo in treated_units and t < treatment_start:
                y += 15.0 * t  # injected pre-trend divergence, treated geo only
            rows.append({"geo": geo, "date": t, "Y": y})
    return pd.DataFrame(rows), treated_units, treatment_start


def test_parallel_trends_test_detects_injected_violation():
    df, treated_units, treatment_start = _make_broken_pretrend_panel()
    result = did_parallel_trends_test(df, treated_units, treatment_start)
    assert result.violation, "An injected linear pre-trend divergence should be caught"
    assert result.p_value <= result.resolution_floor + 1e-9, "should be the most extreme of all placebo draws"
    assert result.interaction_coef > 0


if __name__ == "__main__":
    test_parallel_trends_passes_on_a1_in_both_transforms()
    test_parallel_trends_flags_a2_in_levels_but_not_logs()
    test_parallel_trends_passes_on_a3_small_donor_pool()
    test_parallel_trends_passes_but_lower_power_on_a4()
    test_residual_autocorrelation_detected_across_scenarios()
    test_anticipation_effect_null_on_all_scenarios()
    test_parallel_trends_test_detects_injected_violation()
    print("All tests passed.")

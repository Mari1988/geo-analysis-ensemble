#!/usr/bin/env python3
"""
Assumption-satisfaction diagnostics for geo-lift methods.

Phase 1 of ENSEMBLE_ROADMAP.md: scoring functions that take a canonical-format
panel (geo, date, Y, Y_counterfactual, treated) plus treatment metadata and
return a diagnostic score/flag for a method's identifying assumption. Not yet
wired into any pipeline — see `notebooks/deep_dives/did.ipynb` for the first
application (DiD/Panel Regression's parallel-trends assumption).

DiD's 2-period converter (`data_converters.to_diff_in_diff_format`) collapses
the panel to one row per geo x {pre, post} period mean, which has no
within-pre-period time axis. These diagnostics instead run directly on the
canonical daily panel's pre-period rows (`date < treatment_start`).

Thresholds are read from `config/tools.yaml -> assumption_diagnostics.did`.

**Why the parallel-trends test uses placebo permutation, not asymptotic p-values**:
this study's panels always have exactly one treated geo. Empirically (see
`tests/test_assumption_diagnostics.py`), an OLS fit of the pre-trend
regression with geo-clustered standard errors on the `time:treated_group`
interaction has a 33-50% false-positive rate at a nominal 5% level across
repeated clean (A1) draws — the well-documented "few treated clusters"
problem in DiD/cluster-robust inference (asymptotic cluster-robust SEs need
many clusters *per group* to be reliable; there is only ever one treated
cluster here). `did_parallel_trends_test` instead treats each control geo in
turn as a placebo-treated unit and compares the real interaction coefficient
to that placebo distribution — the same permutation/conformal idiom this
repo's GeoLift wrapper already uses for its own p-value. This also means the
test inherits GeoLift's structural "resolution floor" — with `n` control
geos, the smallest achievable two-sided p-value is `1/(n+1)`, so a scenario
with a small donor pool (e.g. this study's A3, 9 controls -> floor 0.10) can
never reach significance at alpha=0.05 regardless of the true divergence.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import ttest_ind
from statsmodels.regression.linear_model import RegressionResultsWrapper
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import durbin_watson


@dataclass
class ParallelTrendsResult:
    """Pre-period time x treated-group interaction test — DiD's core identifying assumption.

    `p_value`/`violation` come from a placebo permutation test, not the
    interaction term's asymptotic (cluster-robust) OLS p-value — see the
    module-level note on why. `interaction_se` is the naive OLS standard
    error, kept for descriptive/relative-precision comparisons only.
    """
    outcome_transform: str  # "level" or "log"
    interaction_coef: float
    interaction_se: float  # descriptive only; not used for the violation decision
    p_value: float  # two-sided placebo permutation p-value
    alpha: float
    violation: bool  # p_value < alpha
    divergence_pct: float  # accumulated pre-period divergence as a fraction of the treated group's mean level
    n_pre_days: int
    n_control_geos: int
    n_treated_geos: int
    n_placebo: int  # number of control geos used as placebo-treated units
    resolution_floor: float  # minimum achievable p-value = 1 / (n_placebo + 1); a structural power limit, not a data-quality issue


@dataclass
class ResidualDiagnosticsResult:
    """Durbin-Watson + Breusch-Pagan on the pre-trend regression's residuals."""
    outcome_transform: str
    durbin_watson: float  # mean of per-geo DW statistics (see _fit_pretrend_regression note)
    breusch_pagan_stat: float
    breusch_pagan_p_value: float
    n_obs: int


@dataclass
class AnticipationEffectResult:
    """Compares the treated-vs-control gap just before treatment against the earlier pre-period."""
    window_days: int
    alpha: float
    gap_near: float  # mean treated-minus-control gap in the window immediately before treatment_start
    gap_far: float  # mean gap over the rest of the pre-period
    gap_diff: float
    t_stat: float
    p_value: float
    anticipation_detected: bool  # p_value < alpha


def _fit_pretrend_regression(
    df: pd.DataFrame,
    treated_units: list[str],
    treatment_start: int,
    outcome_transform: str = "level",
) -> tuple[RegressionResultsWrapper, pd.DataFrame]:
    """Fit `y ~ time * treated_group` on pre-period rows only.

    Standard errors are clustered by geo: repeated geo-day observations
    within the same geo are not i.i.d., so uncorrected OLS SEs on the
    interaction term would be too narrow.
    """
    if outcome_transform not in ("level", "log"):
        raise ValueError(f"Unknown outcome_transform {outcome_transform!r}; expected 'level' or 'log'")

    pre = df[df["date"] < treatment_start].copy()
    if pre.empty:
        raise ValueError(f"No pre-period rows found before treatment_start={treatment_start}")

    pre["treated_group"] = pre["geo"].isin(treated_units).astype(int)
    pre["time"] = pre["date"].astype(float)
    pre["y"] = np.log(pre["Y"]) if outcome_transform == "log" else pre["Y"]

    model = smf.ols("y ~ time * treated_group", data=pre)
    result = model.fit(cov_type="cluster", cov_kwds={"groups": pre["geo"]})
    return result, pre


def did_parallel_trends_test(
    df: pd.DataFrame,
    treated_units: list[str],
    treatment_start: int,
    alpha: float = 0.05,
    outcome_transform: str = "level",
) -> ParallelTrendsResult:
    """Regress pre-period outcome on time x treated-group; a large/significant
    interaction term means treated and control geos were already trending
    apart before treatment — a violation of DiD's parallel-trends assumption.

    Significance is assessed via placebo permutation (see module docstring),
    not the regression's own asymptotic p-value: each control geo is, in
    turn, treated as a placebo-treated unit against the remaining controls,
    and the real interaction coefficient is compared to that null
    distribution — the two-sided fraction of placebo coefficients at least
    as extreme is the reported p-value.
    """
    result, pre = _fit_pretrend_regression(df, treated_units, treatment_start, outcome_transform)
    term = "time:treated_group"
    coef = float(result.params[term])
    se = float(result.bse[term])

    control_geos = [g for g in df["geo"].unique() if g not in treated_units]
    if len(control_geos) < 2:
        raise ValueError("Need at least 2 control geos to run the placebo permutation test")
    control_pool = df[df["geo"].isin(control_geos)]

    placebo_coefs = []
    for placebo_unit in control_geos:
        placebo_result, _ = _fit_pretrend_regression(control_pool, [placebo_unit], treatment_start, outcome_transform)
        placebo_coefs.append(float(placebo_result.params[term]))
    placebo_coefs = np.array(placebo_coefs)
    n_placebo = len(placebo_coefs)

    p_value = float((np.sum(np.abs(placebo_coefs) >= abs(coef)) + 1) / (n_placebo + 1))
    resolution_floor = 1.0 / (n_placebo + 1)

    # +1: dates are day-inclusive (e.g. days 1..90 span 90 days, not 89).
    pre_period_length = pre["time"].max() - pre["time"].min() + 1
    accumulated_divergence = coef * pre_period_length
    if outcome_transform == "log":
        # a change in log(Y) approximates a pct change in Y directly.
        divergence_pct = accumulated_divergence
    else:
        treated_mean_level = pre.loc[pre["treated_group"] == 1, "Y"].mean()
        divergence_pct = accumulated_divergence / treated_mean_level if treated_mean_level else np.nan

    return ParallelTrendsResult(
        outcome_transform=outcome_transform,
        interaction_coef=coef,
        interaction_se=se,
        p_value=p_value,
        alpha=alpha,
        violation=bool(p_value < alpha),
        divergence_pct=float(divergence_pct),
        n_pre_days=int(pre["date"].nunique()),
        n_control_geos=int(pre.loc[pre["treated_group"] == 0, "geo"].nunique()),
        n_treated_geos=int(pre.loc[pre["treated_group"] == 1, "geo"].nunique()),
        n_placebo=n_placebo,
        resolution_floor=resolution_floor,
    )


def did_residual_diagnostics(
    df: pd.DataFrame,
    treated_units: list[str],
    treatment_start: int,
    outcome_transform: str = "level",
) -> ResidualDiagnosticsResult:
    """Durbin-Watson (autocorrelation) and Breusch-Pagan (heteroskedasticity)
    on the pre-trend regression's residuals — both invalidate the OLS SE
    formula if they fail, independent of whether the parallel-trends test itself passes.
    """
    result, pre = _fit_pretrend_regression(df, treated_units, treatment_start, outcome_transform)
    pre = pre.assign(resid=result.resid.values)

    # Durbin-Watson assumes a single time-ordered series. Pooling residuals
    # across geos without respecting per-geo time order would contaminate the
    # statistic at geo boundaries, so compute DW per geo (sorted by time) and
    # average across geos instead.
    dw_by_geo = pre.sort_values("time").groupby("geo")["resid"].apply(lambda s: durbin_watson(s.values))

    bp_stat, bp_p_value, _, _ = het_breuschpagan(result.resid, result.model.exog)

    return ResidualDiagnosticsResult(
        outcome_transform=outcome_transform,
        durbin_watson=float(dw_by_geo.mean()),
        breusch_pagan_stat=float(bp_stat),
        breusch_pagan_p_value=float(bp_p_value),
        n_obs=int(len(result.resid)),
    )


def did_anticipation_effect_test(
    df: pd.DataFrame,
    treated_units: list[str],
    treatment_start: int,
    window_days: int = 7,
    alpha: float = 0.05,
) -> AnticipationEffectResult:
    """Compares the treated-minus-control gap in the `window_days` immediately
    before treatment against the rest of the pre-period, via Welch's t-test
    over daily gap observations. A significantly larger near-treatment gap
    suggests behavioral anticipation of treatment rather than a clean, flat
    pre-period.
    """
    pre = df[df["date"] < treatment_start].copy()
    treated_mask = pre["geo"].isin(treated_units)

    daily_gap = (
        pre[treated_mask].groupby("date")["Y"].mean()
        - pre[~treated_mask].groupby("date")["Y"].mean()
    ).dropna()

    near_cutoff = treatment_start - window_days
    gap_near = daily_gap[daily_gap.index >= near_cutoff]
    gap_far = daily_gap[daily_gap.index < near_cutoff]

    if len(gap_near) < 2 or len(gap_far) < 2:
        raise ValueError(
            f"Not enough pre-period days ({len(daily_gap)}) to run the "
            f"anticipation-effect test with window_days={window_days}"
        )

    t_stat, p_value = ttest_ind(gap_near.values, gap_far.values, equal_var=False)

    return AnticipationEffectResult(
        window_days=window_days,
        alpha=alpha,
        gap_near=float(gap_near.mean()),
        gap_far=float(gap_far.mean()),
        gap_diff=float(gap_near.mean() - gap_far.mean()),
        t_stat=float(t_stat),
        p_value=float(p_value),
        anticipation_detected=bool(p_value < alpha),
    )

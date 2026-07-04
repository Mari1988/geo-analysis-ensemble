#!/usr/bin/env python3
"""
CausalPy DifferenceInDifferences wrapper — strict 2-period DiD.

Emits two posterior_type rows per panel:
  - ols:   sklearn LinearRegression backend, analytic t-distribution CI
  - bayes: PyMC LinearRegression backend, HDI from the posterior

Data must already be in `to_diff_in_diff_format()` shape (one row per
geo x {pre, post} period mean, with `group`/`post_treatment`/`t` columns).
"""

import time
import warnings
from dataclasses import dataclass

import arviz as az
import causalpy as cp
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

FORMULA = "y ~ 1 + group*post_treatment"


@dataclass
class DiffInDiffResult:
    """Result from a single DiD run, for one posterior type (ols or bayes)."""
    posterior_type: str
    att_level: float
    ci_lower_level: float
    ci_upper_level: float
    significant: bool
    p_value: float
    converged: bool
    rhat_max: float
    ess_bulk_min: float
    ess_tail_min: float
    n_divergences: int
    runtime_seconds: float


def run_diff_in_diff(
    did_df: pd.DataFrame,
    config: dict,
    iteration: int = None,
) -> list[DiffInDiffResult]:
    """Run CausalPy DifferenceInDifferences with both OLS and Bayesian backends."""
    results = []
    if "ols" in config["posteriors"]:
        results.append(_run_ols(did_df, config))
    if "bayes" in config["posteriors"]:
        results.append(_run_bayes(did_df, config, iteration))
    return results


def _run_ols(did_df: pd.DataFrame, config: dict) -> DiffInDiffResult:
    alpha = config["inference"]["alpha"]
    start_time = time.time()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result_obj = cp.DifferenceInDifferences(
                did_df,
                formula=FORMULA,
                time_variable_name=config["time_variable_name"],
                group_variable_name=config["group_variable_name"],
                post_treatment_variable_name=config["post_treatment_variable_name"],
                model=LinearRegression(),
            )
        table = result_obj.effect_summary(alpha=alpha).table
        row = table.iloc[0]
        elapsed = time.time() - start_time
        return DiffInDiffResult(
            posterior_type="ols",
            att_level=float(row["mean"]),
            ci_lower_level=float(row["ci_lower"]),
            ci_upper_level=float(row["ci_upper"]),
            significant=bool(row["ci_lower"] > 0 or row["ci_upper"] < 0),
            p_value=float(row["p_value"]),
            converged=True, rhat_max=np.nan,
            ess_bulk_min=0.0, ess_tail_min=0.0, n_divergences=0,
            runtime_seconds=elapsed,
        )
    except Exception as e:
        print(f"  DiD OLS error: {e}")
        elapsed = time.time() - start_time
        return _fail_result("ols", elapsed)


def _run_bayes(did_df: pd.DataFrame, config: dict, iteration: int = None) -> DiffInDiffResult:
    sampler_cfg = config["sampler"]
    inference_cfg = config["inference"]
    convergence_cfg = config["convergence"]
    retry_cfg = config["retry"]

    draws = sampler_cfg["draws"]
    warmup = sampler_cfg["warmup"]
    target_accept = sampler_cfg["target_accept"]
    chains = sampler_cfg["chains"]

    # Standardize the response using pre-treatment statistics so CausalPy's
    # default Normal(0, 50) beta prior / HalfNormal(1) noise prior (calibrated
    # for roughly unit-scale data) don't shrink the treatment effect toward
    # zero on raw sales-scale data. See run_causalpy.py for the same pattern.
    pre_mask = ~did_df[config["post_treatment_variable_name"]]
    mean_y = did_df.loc[pre_mask, "y"].mean()
    std_y = did_df.loc[pre_mask, "y"].std()
    std_y = std_y if std_y else 1.0
    did_df = did_df.assign(y=(did_df["y"] - mean_y) / std_y)

    result_obj = None
    converged = False
    n_attempts = 0
    max_attempts = retry_cfg["max_retries"] + 1
    rhat_max = np.nan
    ess_bulk_min = 0.0
    ess_tail_min = 0.0
    n_divergences = 0

    start_time = time.time()

    while n_attempts < max_attempts and not converged:
        n_attempts += 1
        sample_kwargs = {
            "draws": draws, "tune": warmup, "chains": chains,
            "target_accept": target_accept, "progressbar": False,
        }
        if iteration is not None:
            sample_kwargs["random_seed"] = iteration
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result_obj = cp.DifferenceInDifferences(
                    did_df,
                    formula=FORMULA,
                    time_variable_name=config["time_variable_name"],
                    group_variable_name=config["group_variable_name"],
                    post_treatment_variable_name=config["post_treatment_variable_name"],
                    model=cp.pymc_models.LinearRegression(sample_kwargs=sample_kwargs),
                )
        except Exception as e:
            print(f"  DiD Bayes error (attempt {n_attempts}): {e}")
            if n_attempts < max_attempts:
                draws *= retry_cfg["rerun_draws_multiplier"]
                target_accept = retry_cfg["rerun_target_accept"]
                continue
            else:
                elapsed = time.time() - start_time
                return _fail_result("bayes", elapsed)

        idata = result_obj.idata
        try:
            rhat_vals = az.rhat(idata).to_array().values.flatten()
            rhat_max = float(np.nanmax(rhat_vals))
        except Exception:
            rhat_max = 999.0
        try:
            ess_bulk_min = float(np.nanmin(
                az.ess(idata, method="bulk").to_array().values.flatten()))
        except Exception:
            ess_bulk_min = 0.0
        try:
            ess_tail_min = float(np.nanmin(
                az.ess(idata, method="tail").to_array().values.flatten()))
        except Exception:
            ess_tail_min = 0.0
        try:
            n_divergences = int(idata.sample_stats["diverging"].values.sum())
        except Exception:
            n_divergences = 0

        rhat_ok = rhat_max < convergence_cfg["rhat_pass"]
        ess_ok = (
            ess_bulk_min >= convergence_cfg["ess_bulk_min"]
            and ess_tail_min >= convergence_cfg["ess_tail_min"]
        )
        if rhat_ok and ess_ok:
            converged = True
        elif rhat_max < convergence_cfg["rhat_rerun"]:
            draws *= retry_cfg["rerun_draws_multiplier"]
        else:
            draws *= retry_cfg["rerun_draws_multiplier"]
            target_accept = retry_cfg["rerun_target_accept"]

    elapsed = time.time() - start_time

    if result_obj is None:
        return _fail_result("bayes", elapsed)

    try:
        hdi_prob = inference_cfg["hdi_prob"]
        # causal_impact is on standardized scale; unstandardize by multiplying
        # by std_y (no mean added back — causal_impact is a group x period
        # contrast, invariant to additive shifts in y).
        causal_impact = result_obj.causal_impact.values.flatten() * std_y
        att_level = float(causal_impact.mean())
        hdi = az.hdi(causal_impact, hdi_prob=hdi_prob)
        ci_lower_level = float(hdi[0])
        ci_upper_level = float(hdi[1])
        significant = (ci_lower_level > 0) or (ci_upper_level < 0)

        return DiffInDiffResult(
            posterior_type="bayes",
            att_level=att_level,
            ci_lower_level=ci_lower_level, ci_upper_level=ci_upper_level,
            significant=significant, p_value=np.nan,
            converged=converged, rhat_max=rhat_max,
            ess_bulk_min=ess_bulk_min, ess_tail_min=ess_tail_min,
            n_divergences=n_divergences, runtime_seconds=elapsed,
        )
    except Exception as e:
        print(f"  DiD Bayes extraction error: {e}")
        return _fail_result("bayes", elapsed, converged=converged, rhat_max=rhat_max,
                             ess_bulk_min=ess_bulk_min, ess_tail_min=ess_tail_min,
                             n_divergences=n_divergences)


def _fail_result(
    posterior_type: str, elapsed: float, converged: bool = False,
    rhat_max: float = np.nan, ess_bulk_min: float = 0.0,
    ess_tail_min: float = 0.0, n_divergences: int = 0,
) -> DiffInDiffResult:
    return DiffInDiffResult(
        posterior_type=posterior_type, att_level=np.nan,
        ci_lower_level=np.nan, ci_upper_level=np.nan,
        significant=False, p_value=np.nan,
        converged=converged, rhat_max=rhat_max,
        ess_bulk_min=ess_bulk_min, ess_tail_min=ess_tail_min,
        n_divergences=n_divergences, runtime_seconds=elapsed,
    )

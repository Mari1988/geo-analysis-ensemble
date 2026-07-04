#!/usr/bin/env python3
"""
CausalPy SyntheticDifferenceInDifferences wrapper — Bayesian-only.

CausalPy's `algorithm()` raises NotImplementedError for any non-PyMC model
on this class regardless of its `supports_ols=True` class attribute, so
this wrapper always constructs a PyMC weight-fitter model and emits a
single posterior_type="bayes" row.

Data must already be in wide format (`to_causalpy_format()` shape: index=date,
columns=geo).
"""

import time
import warnings
from dataclasses import dataclass

import arviz as az
import causalpy as cp
import numpy as np
import pandas as pd


@dataclass
class SyntheticDidResult:
    """Result from a single SyntheticDifferenceInDifferences run (Bayes only)."""
    posterior_type: str
    att_level: float
    ci_lower_level: float
    ci_upper_level: float
    significant: bool
    converged: bool
    rhat_max: float
    ess_bulk_min: float
    ess_tail_min: float
    n_divergences: int
    runtime_seconds: float


def run_synthetic_did(
    wide_df: pd.DataFrame,
    treated_units: list[str],
    treatment_time: int,
    config: dict,
    iteration: int = None,
) -> list[SyntheticDidResult]:
    """Run CausalPy SyntheticDifferenceInDifferences (Bayesian weight-fitter)."""
    sampler_cfg = config["sampler"]
    inference_cfg = config["inference"]
    convergence_cfg = config["convergence"]
    retry_cfg = config["retry"]

    control_units = [c for c in wide_df.columns if c not in treated_units]

    # Standardize each column using its own pre-treatment statistics so
    # CausalPy's default priors on omega0/lambda0/sigma_omega/sigma_lambda
    # (calibrated for roughly unit-scale data — see
    # SyntheticDifferenceInDifferencesWeightFitter.priors_from_data) don't
    # bias the weight fit or destabilize the sampler on raw sales-scale data.
    # Mirrors run_causalpy.py's standardization for the Synthetic Control
    # wrapper, which shares the same wide per-geo-column data shape.
    pre_mask = wide_df.index < treatment_time
    means = wide_df.loc[pre_mask].mean()
    stds = wide_df.loc[pre_mask].std()
    stds = stds.replace(0, 1)
    wide_df = (wide_df - means) / stds

    draws = sampler_cfg["draws"]
    warmup = sampler_cfg["warmup"]
    target_accept = sampler_cfg["target_accept"]
    chains = sampler_cfg["chains"]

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
                result_obj = cp.SyntheticDifferenceInDifferences(
                    wide_df,
                    treatment_time=treatment_time,
                    control_units=control_units,
                    treated_units=treated_units,
                    model=cp.pymc_models.SyntheticDifferenceInDifferencesWeightFitter(
                        sample_kwargs=sample_kwargs,
                    ),
                )
        except Exception as e:
            print(f"  SyntheticDID error (attempt {n_attempts}): {e}")
            if n_attempts < max_attempts:
                draws *= retry_cfg["rerun_draws_multiplier"]
                target_accept = retry_cfg["rerun_target_accept"]
                continue
            else:
                elapsed = time.time() - start_time
                return [_fail_result(elapsed)]

        idata = result_obj.model.idata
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
        return [_fail_result(elapsed)]

    try:
        hdi_prob = inference_cfg["hdi_prob"]
        # tau_posterior is on the treated unit's standardized scale (it's a
        # double-difference of the treated series against the synthetic
        # control fit to match that same standardized series). Unstandardize
        # by multiplying by the treated unit's own pre-treatment std — no
        # mean added back, since tau is additive-shift-invariant. Assumes a
        # single treated unit, which is this study's only usage today.
        treated_std = float(stds[treated_units].mean())
        tau = result_obj.tau_posterior.values.flatten() * treated_std
        att_level = float(tau.mean())
        hdi = az.hdi(tau, hdi_prob=hdi_prob)
        ci_lower_level = float(hdi[0])
        ci_upper_level = float(hdi[1])
        significant = (ci_lower_level > 0) or (ci_upper_level < 0)

        return [SyntheticDidResult(
            posterior_type="bayes",
            att_level=att_level,
            ci_lower_level=ci_lower_level, ci_upper_level=ci_upper_level,
            significant=significant,
            converged=converged, rhat_max=rhat_max,
            ess_bulk_min=ess_bulk_min, ess_tail_min=ess_tail_min,
            n_divergences=n_divergences, runtime_seconds=elapsed,
        )]
    except Exception as e:
        print(f"  SyntheticDID extraction error: {e}")
        return [_fail_result(elapsed, converged=converged, rhat_max=rhat_max,
                              ess_bulk_min=ess_bulk_min, ess_tail_min=ess_tail_min,
                              n_divergences=n_divergences)]


def _fail_result(
    elapsed: float, converged: bool = False,
    rhat_max: float = np.nan, ess_bulk_min: float = 0.0,
    ess_tail_min: float = 0.0, n_divergences: int = 0,
) -> SyntheticDidResult:
    return SyntheticDidResult(
        posterior_type="bayes", att_level=np.nan,
        ci_lower_level=np.nan, ci_upper_level=np.nan,
        significant=False,
        converged=converged, rhat_max=rhat_max,
        ess_bulk_min=ess_bulk_min, ess_tail_min=ess_tail_min,
        n_divergences=n_divergences, runtime_seconds=elapsed,
    )

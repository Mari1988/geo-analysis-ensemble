#!/usr/bin/env python3
"""
CausalPy PanelRegression wrapper — two-way fixed effects via dummies or
demeaning (`config["fe_method"]`; see CausalPy's own
`Literal["dummies", "demeaned"]`).

Emits two posterior_type rows per panel:
  - ols:   sklearn LinearRegression backend; treatment coefficient extracted
           via statsmodels.OLS on CausalPy's own design matrix (CausalPy
           has no built-in effect_summary() for this class). Under
           `fe_method="demeaned"`, statsmodels only sees the demeaned design
           matrix, so its own df_resid doesn't account for the fixed
           effects' degrees of freedom -- corrected manually, see `_run_ols`.
  - bayes: PyMC LinearRegression backend; treatment coefficient extracted
           from the `beta` posterior, HDI via arviz

Data must already be in `to_panel_regression_format()` shape (long panel
with `geo`, `date`, `Y`, `treatment` columns).
"""

import time
import warnings
from dataclasses import dataclass

import arviz as az
import causalpy as cp
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.linear_model import LinearRegression

TREATMENT_COEF_NAME = "treatment"


@dataclass
class PanelRegressionResult:
    """Result from a single PanelRegression run, for one posterior type."""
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


def run_panel_regression(
    panel_df: pd.DataFrame,
    config: dict,
    iteration: int = None,
) -> list[PanelRegressionResult]:
    """Run CausalPy PanelRegression with both OLS and Bayesian backends."""
    results = []
    if "ols" in config["posteriors"]:
        results.append(_run_ols(panel_df, config))
    if "bayes" in config["posteriors"]:
        results.append(_run_bayes(panel_df, config, iteration))
    return results


def _fit_panel_regression(panel_df: pd.DataFrame, config: dict, model):
    return cp.PanelRegression(
        data=panel_df,
        formula=config["formula"],
        unit_fe_variable=config["unit_fe_variable"],
        time_fe_variable=config["time_fe_variable"],
        fe_method=config["fe_method"],
        model=model,
    )


def _run_ols(panel_df: pd.DataFrame, config: dict) -> PanelRegressionResult:
    alpha = config["inference"]["alpha"]
    start_time = time.time()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result_obj = _fit_panel_regression(panel_df, config, LinearRegression())

        idx = result_obj.labels.index(TREATMENT_COEF_NAME)
        X = np.asarray(result_obj.design["X"])
        y = np.asarray(result_obj.design["y"]).flatten()
        sm_res = sm.OLS(y, X).fit()

        att_level = float(sm_res.params[idx])
        se = float(sm_res.bse[idx])
        df_resid = float(sm_res.df_resid)

        if config["fe_method"] == "demeaned":
            # sm.OLS() only sees the already-demeaned design matrix (just the
            # intercept + treatment column), so its own df_resid = N - 2 does
            # NOT subtract the degrees of freedom the demeaning transform
            # itself consumed -- (n_geos - 1) unit means + (n_dates - 1) time
            # means. Left uncorrected, SEs are systematically too small
            # (anti-conservative), which can flip significance right at the
            # alpha boundary. "dummies" mode doesn't need this: its design
            # matrix includes the FE dummy columns directly, so statsmodels'
            # own df_resid already accounts for them correctly.
            n_geos = panel_df["geo"].nunique()
            n_dates = panel_df["date"].nunique()
            df_resid_corrected = df_resid - (n_geos - 1) - (n_dates - 1)
            se = se * np.sqrt(df_resid / df_resid_corrected)
            df_resid = df_resid_corrected

        t_crit = stats.t.ppf(1 - alpha / 2, df_resid)
        ci_lower = att_level - t_crit * se
        ci_upper = att_level + t_crit * se
        t_stat = att_level / se
        p_value = float(2 * (1 - stats.t.cdf(abs(t_stat), df_resid)))

        elapsed = time.time() - start_time
        return PanelRegressionResult(
            posterior_type="ols",
            att_level=att_level,
            ci_lower_level=float(ci_lower), ci_upper_level=float(ci_upper),
            significant=bool(ci_lower > 0 or ci_upper < 0),
            p_value=p_value,
            converged=True, rhat_max=np.nan,
            ess_bulk_min=0.0, ess_tail_min=0.0, n_divergences=0,
            runtime_seconds=elapsed,
        )
    except Exception as e:
        print(f"  PanelRegression OLS error: {e}")
        elapsed = time.time() - start_time
        return _fail_result("ols", elapsed)


def _run_bayes(panel_df: pd.DataFrame, config: dict, iteration: int = None) -> PanelRegressionResult:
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
    pre_mask = panel_df["treatment"] == 0
    mean_y = panel_df.loc[pre_mask, "Y"].mean()
    std_y = panel_df.loc[pre_mask, "Y"].std()
    std_y = std_y if std_y else 1.0
    panel_df = panel_df.assign(Y=(panel_df["Y"] - mean_y) / std_y)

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
                result_obj = _fit_panel_regression(
                    panel_df, config,
                    cp.pymc_models.LinearRegression(sample_kwargs=sample_kwargs),
                )
        except Exception as e:
            print(f"  PanelRegression Bayes error (attempt {n_attempts}): {e}")
            if n_attempts < max_attempts:
                draws *= retry_cfg["rerun_draws_multiplier"]
                target_accept = retry_cfg["rerun_target_accept"]
                continue
            else:
                elapsed = time.time() - start_time
                return _fail_result("bayes", elapsed)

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
        return _fail_result("bayes", elapsed)

    try:
        hdi_prob = inference_cfg["hdi_prob"]
        idx = result_obj.labels.index(TREATMENT_COEF_NAME)
        beta = result_obj.model.idata.posterior["beta"]
        # beta is on standardized scale; unstandardize by multiplying by
        # std_y (no mean added back — the treatment coefficient is a
        # contrast, invariant to additive shifts in Y).
        coef_samples = beta.isel(coeffs=idx).values.flatten() * std_y

        att_level = float(coef_samples.mean())
        hdi = az.hdi(coef_samples, hdi_prob=hdi_prob)
        ci_lower_level = float(hdi[0])
        ci_upper_level = float(hdi[1])
        significant = (ci_lower_level > 0) or (ci_upper_level < 0)

        return PanelRegressionResult(
            posterior_type="bayes",
            att_level=att_level,
            ci_lower_level=ci_lower_level, ci_upper_level=ci_upper_level,
            significant=significant, p_value=np.nan,
            converged=converged, rhat_max=rhat_max,
            ess_bulk_min=ess_bulk_min, ess_tail_min=ess_tail_min,
            n_divergences=n_divergences, runtime_seconds=elapsed,
        )
    except Exception as e:
        print(f"  PanelRegression Bayes extraction error: {e}")
        return _fail_result("bayes", elapsed, converged=converged, rhat_max=rhat_max,
                             ess_bulk_min=ess_bulk_min, ess_tail_min=ess_tail_min,
                             n_divergences=n_divergences)


def _fail_result(
    posterior_type: str, elapsed: float, converged: bool = False,
    rhat_max: float = np.nan, ess_bulk_min: float = 0.0,
    ess_tail_min: float = 0.0, n_divergences: int = 0,
) -> PanelRegressionResult:
    return PanelRegressionResult(
        posterior_type=posterior_type, att_level=np.nan,
        ci_lower_level=np.nan, ci_upper_level=np.nan,
        significant=False, p_value=np.nan,
        converged=converged, rhat_max=rhat_max,
        ess_bulk_min=ess_bulk_min, ess_tail_min=ess_tail_min,
        n_divergences=n_divergences, runtime_seconds=elapsed,
    )

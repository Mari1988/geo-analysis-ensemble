# Geo Model Selection — Notebook Reference

This document tracks the implementation details behind
`notebooks/tool_comparison_walkthrough.ipynb`, a pedagogical notebook that draws
one sample panel per scenario and runs each geo-experiment method on it, so you
can see exactly what each method sees and how it responds — as opposed to the main
study's 1,000-iteration Monte Carlo runs in `results/`.

It is meant to grow as more methods are added (see **Planned methods** below). Keep
this file in sync with the notebook: when a method's wrapper, config, or output
schema changes, update the corresponding section here.

## Scope today

Implemented in the notebook: **GeoLift**, **Google Matched Markets (TBR)**,
**CausalImpact (BSTS)**, **Difference-in-Differences** (OLS + Bayesian),
**Panel Regression** (OLS + Bayesian), **Synthetic Difference-in-Differences**
(Bayesian only). CausalPy's Bayesian Synthetic Control is excluded from this
notebook for now (it's covered in the full study; its longer runtime doesn't fit
a single-draw walkthrough as naturally as the other CausalPy methods).

**Per-method deep dives live separately**: `ENSEMBLE_ROADMAP.md`'s Phase 1
assumption/diagnostic work ships as its own notebook series under
`notebooks/deep_dives/` — one notebook per method covering its identifying
assumption(s), tunable DGP parameters, and diagnostic scoring functions
(`src/python/assumption_diagnostics.py`) in depth, starting with
`did.ipynb`. This notebook (`tool_comparison_walkthrough.ipynb`) keeps its
original role: a single cross-method comparison, not a per-method deep dive.

## Real-data walkthrough

`notebooks/real_data_walkthrough.ipynb` is a separate, parallel notebook that runs
GeoLift, Google Matched Markets, CausalImpact, and Panel Regression (TWFE) against
**10 real advertiser geo-lift test exports** instead of synthetic panels, grouped
into three test-design buckets: Holdout, Scale, Activation (from each file's
`test_type` column — see below). It's a first pass, tracked as a parallel track in
`ENSEMBLE_ROADMAP.md` (prerequisite for eventually running Phase 1's assumption
diagnostics on real data instead of only A1-A4). This section documents what's
different from the synthetic notebook above; consult `ENSEMBLE_ROADMAP.md`'s
Decision Log / Assumptions Log for the full rationale behind each choice.

### Source data and schema

All 10 files (client-identifying, not committed — see `.gitignore`'s `/data/`
entry) share one 42-column export schema: one row per (geo, week), DMA-level
geos, with `test_geo_indicator`/`control_geo_indicator` (static per geo; a geo
with both `=0` is an "excluded/buffer" geo, present in 6/10 files), a static
per-file `test_type` (Holdout/Scale/Activation), `test_period_indicator`
(0=pre/1=test), `kpi_value` (the outcome), and `test_start_date`/`test_end_date`.

**`test_type` is authoritative over the filename**: 3 of the 10 filenames disagree
with their own `test_type` column value —
`client10109_test125_cell256_Meta_and_YouTube_-_Holdout_and_Scale_Adwords_Brand_Video_-_ScaleUp.csv`
(`test_type=Scale`),
`client10205_test325_cell559_Oct2025_Geospatial_ActivationTest_Instagram_Facebook_Prospecting_-_ScaleUp.csv`
(`test_type=Scale`), and
`client10226_test424_cell703_MultiChannel_Scaleup_zip_Facebook_Meta_Prospecting_Retargeting_Demand_gen_NB-_Activat.csv`
(`test_type=Activation`, and its filename's "zip" claim about geo granularity is
also wrong — the data says DMA like every other file).

### `src/python/real_data_loader.py`

`load_real_dataset(csv_path)` returns `(panel_df, meta)`:
- `panel_df`: canonical shape for modeling — `geo` (=`geo_id`, the canonical join
  key — see below), `date` (real calendar date), `date_idx` (1-indexed rank over
  the file's own sorted unique dates — no synthetic anchor-date trick needed, real
  files already carry genuine dates), `Y` (=`kpi_value`), `treated` (bool).
  Excluded/buffer geos are dropped entirely (user-confirmed).
- `meta` (`RealDataMeta`): `treated_units`/`control_units`/`excluded_units`,
  `treatment_start`/`treatment_end` (integer `date_idx`, derived from
  `test_period_indicator` and cross-checked against `test_start_date`/
  `test_end_date` — `period_indicator_mismatches` reports any disagreement; all 10
  files currently have zero), `scenario_bucket`, `geo_name_map` (display only),
  and diagnostics (`imputed_row_pct`, `negative_kpi_row_count`, `n_weeks`, etc.).
- Also writes a **prepared CSV** per file to `data/real_prepared/` (gitignored):
  all original rows (including excluded geos, flagged via `excluded_geo` rather
  than dropped) plus the derived `geo`/`date_idx`/`treatment_start_idx`/
  `treatment_end_idx` columns, specifically so these can be inspected/tested
  independently of any notebook or loader code.

**`geo_id`, not `geo_name`, is the canonical key** end-to-end: `geo_name` values
contain commas/punctuation (e.g. `"Portland-Auburn,ME"`) that risk CSV-quoting
bugs in the R subprocess path and get silently mangled by `run_causalimpact.R`'s
`make.names()` sanitization. `geo_name` is retained only as a display label.

### `src/python/real_data_converters.py`

Real-data-native converters for GeoLift/CausalImpact/Google MM — simpler than
`data_converters.py`'s synthetic-study converters since there's no fake anchor
date to manufacture:
- `to_geolift_format_real(panel_df)` → `location`, `date` ("yyyy-mm-dd" string), `Y`.
- `to_causalimpact_format_real(panel_df)` → `geo`, `date`, `Y` (matches
  `run_causalimpact.R`'s required columns directly).
- `to_google_mm_format_real(panel_df, treated_units, treatment_start)` → `date`
  (already datetime), `geo`, `response`, `period`, `group`, `cost=0.0`.
- Panel Regression reuses `data_converters.to_panel_regression_format` directly
  (no real-data-specific version needed — confirmed no synthetic-only assumptions
  in that function).

### What changed in the tool wrappers themselves

- **`src/R/run_causalimpact.R`**: gained a `--season_duration` CLI arg (default
  `"1"`, so `run_tools.py`'s synthetic-study calls are unaffected) enabling
  quarter-of-year seasonality (`nseasons=4, season_duration=13`) on real weekly
  data with enough history. Also now **aggregates multiple treated locations into
  a single summed response series** before fitting — CausalImpact's `data`
  argument only supports one response series; selecting multiple treated columns
  as leading columns (the old behavior) would have silently fed the 2nd..Nth
  treated geo into the model as control covariates. This path was never exercised
  by the synthetic study (`panel_dgp.py`'s `SCENARIOS` all use `n_treated=1`) but
  several real files have 10-56 treated geos. This is a general bug fix, not a
  real-data-only special case.
- **`src/python/run_panel_regression.py`**: real data uses `fe_method="demeaned"`
  (`config/tools.yaml → real_data.panel_regression`) instead of `"dummies"` — the
  installed CausalPy already supports both natively
  (`causalpy/experiments/panel_regression.py`'s `Literal["dummies", "demeaned"]`),
  exact for balanced panels (true for all 10 real files). This surfaced a real bug
  in the wrapper's OLS refit: `sm.OLS(y, X).fit()` on the demeaned design matrix
  only sees an intercept + treatment column, so its own `df_resid` doesn't
  subtract the degrees of freedom the demeaning transform itself consumed —
  standard errors were anti-conservative (confirmed: flipped a p=0.048
  "significant" result to the correct p=0.050 "not significant" on a real 209-geo
  file, matching `"dummies"` mode exactly once corrected). Fixed with a manual
  `df_resid` correction applied only under `fe_method="demeaned"`; `"dummies"`
  mode (used by the synthetic study) is untouched.

### Result schema — real data has no ground truth

Unlike the synthetic study's `normalize_result()` (which uses `compute_att.py`'s
`true_att_level`/`true_cf_mean` from the DGP's `Y_counterfactual` to compute a
unified `att_pct` and `covered` field, identical denominator across all tools),
real data has no ground truth to normalize against. `notebooks/real_data_walkthrough.ipynb`'s
schema instead reports:

| Field | Meaning |
|---|---|
| `att_level` | point estimate, level scale — **the only field comparable across all 4 methods** |
| `att_pct_native` | that tool's own `att_level / avg_cf`, where `avg_cf` is *that tool's own* fitted/predicted counterfactual (GeoLift/CausalImpact/Google MM only — confirmed by reading each wrapper directly) |
| `att_pct_native_definition` | short string documenting what `att_pct_native` is actually against, since it differs per tool |
| `ci_lower_level`/`ci_upper_level`/`ci_width` | CI bounds, level scale |
| `significant` | tool's own significance flag (CI excludes zero) |
| `runtime_seconds` | wall-clock time |

`att_pct_native` is **explicitly not comparable across tools** as a unified
percentage — there is no shared denominator without a true counterfactual. Panel
Regression (TWFE) has no native `att_pct` at all (its formula yields a level
coefficient directly) — left blank rather than backed into an invented
pre-period-baseline denominator (an approach considered and rejected on review;
see `ENSEMBLE_ROADMAP.md`'s Decision Log). There is no `covered` field.

Panel Regression also runs **OLS only** in this first pass (no Bayesian
posterior) — confirmed the Bayesian backend converges fine under
`fe_method="demeaned"` too, but OLS-only keeps this first walkthrough fast and
avoids MCMC convergence tuning distracting from the first look at real data.

## Data generating process

`src/python/panel_dgp.py` is a Python port of the DGP in `src/R/generate_panels.R`,
built specifically so the notebook doesn't need to shell out to R just to draw a
panel. It does **not** need to bit-match R's RNG — only to reproduce the same
statistical structure — since the notebook is for exploration/teaching, not for
reproducing the committed golden results in `results/`.

DGP for each geo `i` at time `t`:

```
Y_cf[i,t] = baseline_i * trend_t * season_t * exp(noise_level * scale_i * ar_noise[i,t])
scale_i   = sqrt(noise_baselines_i / mean(noise_baselines))
Y[i,t]    = Y_cf[i,t] * (1 + effect_pct)   # treated geo(s), post-period only
```

- `draw_baselines(n_geos, baseline_mean, baseline_spread, seed)` — log-normal geo
  baselines, sorted ascending, named `"City 1"..."City N"`.
- `select_treated(baselines, n_treated)` — picks the geo(s) closest to the median
  baseline.
- `generate_panel(...)` — AR(1) noise per geo, shared trend + weekly seasonality,
  sqrt noise scaling, multiplicative treatment effect. Returns the canonical long
  format: `geo, date, Y, Y_counterfactual, treated`.
- `generate_scenario_panel(scenario_id, effect_pct, seed)` — resolves scenario
  overrides on top of `DEFAULTS`, applies A2's outlier inflation to the treated
  geo's baseline *after* selection (keeping pre-inflation baselines for noise
  scaling — mirrors the subtlety in `generate_panels.R` lines 385–390), and returns
  `(df, metadata)` where `metadata = {treated_units, treatment_start, treatment_end,
  effect_pct}`.

### Scenarios (`SCENARIOS` dict, overrides on top of `DEFAULTS`)

| Scenario | Name | Override | Stress test |
|---|---|---|---|
| A1 | Textbook | none | Clean data, well-behaved donor pool (baseline) |
| A2 | Outlier (5x) | `outlier=True` | Treated geo inflated 5x — convex hull violation |
| A3 | Small donor pool | `n_control=9` | 10 total geos (1 treated + 9 controls) |
| A4 | Short pre-treatment | `total_days=45, pre_days=30` | 30 pre-treatment days instead of 90 |

Tests: `tests/test_panel_dgp.py`.

## Method implementations (current)

Each method is wired into the notebook's `run_all_tools(df, meta)` function, which
calls each method's wrapper and returns a dict keyed by method name. Results are
then normalized by `normalize_result(tool, result, true_att_level, true_cf_mean)`
into a common schema before comparison — see **Common result schema** below.

### GeoLift — Augmented Synthetic Control (Ridge + conformal)

- **Wrapper**: `run_geolift_subprocess()` in `src/python/run_tools.py`, imported
  directly into the notebook (no changes made to this file).
- **Mechanism**: shells out to `Rscript src/R/run_geolift.R` (unchanged production
  script). Panel is converted to GeoLift's `location, date, Y` format via
  `to_geolift_format()` in `src/python/data_converters.py`, written to a temp CSV,
  and the R script's JSON result is read back.
- **Config**: `config/tools.yaml → geolift.alpha` (0.05 → 95% CI).
- **Caveat**: paths inside `run_geolift_subprocess` are relative to the repo root.
  The notebook does `os.chdir(REPO_ROOT)` in its setup cell so this works
  regardless of where Jupyter's working directory started (e.g. if opened from
  `notebooks/`, not the repo root).

### Google Matched Markets — Time-Based Regression (TBR)

- **Wrapper**: `run_google_mm()` in `src/python/run_google_mm.py`, called directly
  (no subprocess — deterministic OLS).
- **Mechanism**: panel converted to TBR format via `to_google_mm_format()` (adds
  `period`/`group`/`cost` columns, encodes geo as int, converts `date` to
  `datetime64`).
- **Config**: `config/tools.yaml → google_mm` (`confidence_level: 0.95`, `tails: 2`,
  `use_cooldown: false`).

### CausalImpact — BSTS (local level + spike-and-slab)

- **Wrapper**: `run_causalimpact_subprocess()` in `src/python/run_tools.py`,
  imported directly into the notebook.
- **Mechanism**: shells out to `Rscript src/R/run_causalimpact.R` (unchanged
  production script). No converter needed — just slices `geo, date, Y` from the
  canonical panel.
- **Config**: `config/tools.yaml → causalimpact` (`alpha: 0.05`,
  `model_args.nseasons: 7`, `model_args.niter: 2000`).
- **Caveat**: same repo-root-relative-path issue as GeoLift; covered by the same
  `os.chdir(REPO_ROOT)` fix.

### Difference-in-Differences (DiD) — 2-period, OLS + Bayesian

- **Wrapper**: `run_diff_in_diff()` in `src/python/run_diff_in_diff.py`. Returns a list
  of two `DiffInDiffResult` rows (`posterior_type` = `"ols"` or `"bayes"`).
- **Mechanism**: `causalpy.experiments.diff_in_diff.DifferenceInDifferences` fit with
  formula `"y ~ 1 + group*post_treatment"`. The daily panel is collapsed to one row per
  geo x {pre, post} period mean first (`to_diff_in_diff_format()` in
  `src/python/data_converters.py`), since DiD here is a strict 2-period design (matches
  CausalPy's own bundled example dataset shape). OLS uses `sklearn.LinearRegression`
  and reads CI/p-value from `result.effect_summary(alpha=...)`. Bayes uses
  `causalpy.pymc_models.LinearRegression` and reads the HDI directly off
  `result.causal_impact` via `arviz.hdi`.
- **Config**: `config/tools.yaml → diff_in_diff` (`formula`, `time_variable_name`,
  `group_variable_name`, `post_treatment_variable_name`, `posteriors: [ols, bayes]`,
  `inference.hdi_prob: 0.95`, `inference.alpha: 0.05`, plus the same
  `sampler`/`convergence`/`retry` structure as `causalpy`).
- **Standardization**: the Bayes fit standardizes `y` using pre-period
  (`post_treatment == False`) mean/std before fitting — CausalPy's default
  `beta ~ Normal(0, 50)` prior otherwise shrinks the treatment effect toward zero
  on raw sales-scale data (this was a real bug: true ATT ≈300 was reported as
  ≈34 before the fix). `causal_impact` is rescaled back to level by multiplying
  by `std_y` (no mean added back — it's a group×period contrast). OLS is
  scale-invariant and untouched. See the "CausalPy Bayesian wrappers must
  standardize before fitting" note in `CLAUDE.md`.

#### Assumptions & Diagnostics

DiD's core identifying assumption is **parallel trends**: absent treatment,
the treated geo and controls would have moved together. Three diagnostics
live in `src/python/assumption_diagnostics.py` (Phase 1 of
`ENSEMBLE_ROADMAP.md`; not yet wired into the main `run_tools.py` pipeline),
worked through in depth in `notebooks/deep_dives/did.ipynb` and validated in
`tests/test_assumption_diagnostics.py`. All three run on the canonical daily
panel's pre-period rows directly (`date < treatment_start`) — the DiD
converter's 2-period collapse (`to_diff_in_diff_format`) has no
within-pre-period time axis to test against.

- **`did_parallel_trends_test(df, treated_units, treatment_start, alpha, outcome_transform)`**
  — regresses pre-period `Y` (or `log(Y)`) on `time * treated_group`; the
  interaction coefficient is the pre-period trend divergence. Significance
  comes from a **placebo permutation test** (each control geo, in turn,
  treated as a placebo-treated unit against the rest), not the regression's
  own asymptotic p-value — with exactly one real treated geo per panel, an
  asymptotic cluster-robust p-value here had an empirically-confirmed
  33-50% false-positive rate at a nominal 5% level (the "few treated
  clusters" problem in DiD inference). The permutation approach mirrors
  GeoLift's own placebo/conformal p-value and is well-calibrated in the same
  check. Consequence: it inherits GeoLift's structural **resolution floor**
  `1/(n_control_geos + 1)` — with this study's A3 (9 controls), the floor is
  0.10, above `alpha=0.05`, so this test can never flag a violation on A3
  regardless of the true divergence size.
- **`did_residual_diagnostics(df, treated_units, treatment_start, outcome_transform)`**
  — Durbin-Watson (mean of per-geo statistics, to avoid contaminating the
  series at geo boundaries) and Breusch-Pagan, on the same pre-trend
  regression's residuals. Descriptive/heuristic, like GeoLift's own DW-style
  check, not a strict hypothesis test given the DGP's AR(1) noise structure.
- **`did_anticipation_effect_test(df, treated_units, treatment_start, window_days, alpha)`**
  — Welch's t-test comparing the treated-minus-control gap in the
  `window_days` immediately before treatment against the rest of the
  pre-period; flags a suspicious pre-treatment trend break.

**Config**: `config/tools.yaml → assumption_diagnostics.did` (`alpha: 0.05`,
`outcome_transforms: [level, log]` — both are run by default since the DGP
is multiplicative and a level-only test would flag any panel with
heterogeneous geo baselines, not just deliberately outlier ones;
`anticipation_window_days: 7`; `cluster_robust_se: true`, used for the
pre-trend regression's descriptive `interaction_se` only, not for the
violation decision).

**Validated behavior on A1-A4** (see `tests/test_assumption_diagnostics.py`
and `notebooks/deep_dives/did.ipynb` for the full walkthrough): A1 passes
cleanly in both transforms; A2 (5x outlier baseline) flags a violation in
levels but not logs — the concrete case behind the remediation menu's
"trends parallel in logs but not levels" row below; A3 passes but hits its
resolution floor rather than genuinely confirming the assumption; A4 passes
with visibly lower power (larger descriptive `interaction_se`) than A1.
Residual DW sits well below 2 on all four scenarios (structural AR(1) noise
in the DGP); the anticipation-effect test is a clean true negative
everywhere (the DGP has no anticipation mechanism). Not yet validated on any
panel with more than one treated geo.

### Panel Regression — two-way FE via dummies, OLS + Bayesian

- **Wrapper**: `run_panel_regression()` in `src/python/run_panel_regression.py`.
  Returns a list of two `PanelRegressionResult` rows.
- **Mechanism**: `causalpy.experiments.panel_regression.PanelRegression` fit with
  formula `"Y ~ C(geo) + C(date) + treatment"`, `fe_method="dummies"` (panel sizes in
  this study — 9-49 control geos, 45-120 days — are small enough that dummy blow-up
  isn't a concern). Data keeps the canonical long shape plus a binary `treatment`
  column (`to_panel_regression_format()`). `PanelRegression.effect_summary()`
  unconditionally raises `NotImplementedError` for this class, so extraction is
  manual: OLS refits `statsmodels.OLS` on CausalPy's own design matrix
  (`result.design["X"]`/`["y"]`) to get a CI/p-value for the `treatment` coefficient;
  Bayes pulls the `treatment` coefficient's posterior samples out of
  `result.model.idata.posterior["beta"]` (indexed via `result.labels`) and takes the HDI.
- **Config**: `config/tools.yaml → panel_regression` (`formula`, `unit_fe_variable`,
  `time_fe_variable`, `fe_method`, `posteriors: [ols, bayes]`, same
  `inference`/`sampler`/`convergence`/`retry` structure as `causalpy`).
- **Standardization**: same bug/fix as DiD above — the Bayes fit standardizes `Y`
  using the `treatment == 0` rows' mean/std before fitting, and rescales the
  `treatment` coefficient's posterior samples back to level by multiplying by
  `std_Y`. OLS is scale-invariant and untouched.

### Synthetic Difference-in-Differences (SDID) — Bayesian only

- **Wrapper**: `run_synthetic_did()` in `src/python/run_synthetic_did.py`. Always
  returns a single-element list (`posterior_type="bayes"`).
- **Mechanism**: `causalpy.experiments.synthetic_difference_in_differences.SyntheticDifferenceInDifferences`,
  reusing `to_causalpy_format()`'s wide panel as-is (no new converter needed) — the
  same shape already used for the main study's CausalPy Synthetic Control. CausalPy's
  `algorithm()` raises `NotImplementedError` for any non-PyMC model on this class
  regardless of its `supports_ols=True` class attribute, so the wrapper always
  constructs `causalpy.pymc_models.SyntheticDifferenceInDifferencesWeightFitter`. ATT
  is read directly off `result.tau_posterior` (the paper's literal double-difference
  estimator — a deterministic transform of the fitted unit/time weight posteriors, not
  `effect_summary()`'s generic SC-style "average impact" statistic, which is a
  different estimand for this method) via `arviz.hdi`.
- **Config**: `config/tools.yaml → synthetic_did` (`posteriors: [bayes]`, same
  `inference`/`sampler`/`convergence`/`retry` structure as `causalpy`).
- **Standardization**: `wide_df` is standardized per-column (control **and**
  treated units) on pre-treatment mean/std before fitting, mirroring
  `run_causalpy.py`'s Synthetic Control wrapper — CausalPy's
  `SyntheticDifferenceInDifferencesWeightFitter` priors
  (`sigma_omega`/`sigma_lambda ~ HalfNormal(1)`, `omega0`/`lambda0 ~ Normal(0, 5)`)
  assume unit-scale data too, and were biasing `tau_posterior` on raw sales-scale
  panels (a true ATT ≈300 was reported as ≈-43, wrong sign). `tau_posterior` is
  rescaled back to level by multiplying by the treated unit's own pre-treatment
  std (assumes a single treated unit, matching this study's actual usage today).
  This fix reduced but did **not** fully resolve SDID's convergence problems
  (divergences dropped ~420→~25 post-fix, but `rhat_max` stayed ~2.1) — the
  funnel-like weight-simplex geometry documented in `config/tools.yaml`'s
  `synthetic_did` comment remains the primary non-convergence driver.

## Common result schema

`normalize_result()` maps every method's raw output into:

| Field | Meaning |
|---|---|
| `tool` | method name |
| `att_level` | point estimate, level scale |
| `att_pct` | point estimate ÷ **true** counterfactual mean (unified denominator across all tools — not each tool's own estimated counterfactual) |
| `ci_lower_level` / `ci_upper_level` | CI bounds, level scale |
| `ci_width` | `ci_upper_level - ci_lower_level` |
| `covered` | does the level-scale CI contain the true ATT? (`compute_att.check_coverage`) |
| `significant` | tool's own significance flag (CI excludes zero) |
| `runtime_seconds` | wall-clock time for that method |

This mirrors the fair-comparison protocol already enforced in
`src/python/compute_att.py` for the main study: **coverage uses level-scale CIs,
not %-scale**, and **ATT% uses the true DGP counterfactual as denominator for all
tools**.

`compute_true_att(df, treated_units, treatment_start)` returns
`(true_att_level, true_att_pct, true_cf_mean)` and is the ground truth every
method is compared against.

## Notebook structure

1. **Intro** — scenario table + what to watch for per method.
2. **Setup** — imports, `os.chdir(REPO_ROOT)`, load `config/tools.yaml`.
3. **Generate one sample panel per scenario** — `generate_scenario_panel()` for
   A1–A4 at `effect_pct=0.075`, `seed=1`; raw time-series plot per scenario
   (control lines light gray, control average dark navy `#2f465b`, treated geo
   coral `#E87461`, treatment start as a dashed line — same visual language as
   `figures/scenario_timeseries.png`).
4. **Run each method on each scenario** — `run_all_tools()`.
5. **Compare against true ATT** — `normalize_result()` → per-scenario comparison
   `DataFrame`.
6. **Forest plot per scenario** — true ATT as vertical line, each method's point
   estimate ± CI as a horizontal bar.
7. **Cross-scenario summary table** — one combined `DataFrame` (scenario × method).
8. **Discussion prompts** — guided questions per scenario tying observed
   bias/coverage/CI-width back to each method's mechanism.

## Adding a new method

To add a method (e.g. one of the planned ones below), follow this checklist:

1. **Wrapper**: implement (or reuse, if it already exists in `src/python/` or
   `src/R/`) a function that takes the canonical panel (or its converted format)
   plus treatment metadata, and returns a result with at least: `att_level`,
   `ci_lower_level`, `ci_upper_level`, `significant`, `runtime_seconds`.
   - If it's an R method with no Python bindings, follow the existing subprocess
     pattern (`run_geolift_subprocess` / `run_causalimpact_subprocess` in
     `src/python/run_tools.py`) — CSV in, JSON out, paths relative to repo root.
   - If it's a pure Python/statsmodels method, a direct call is simpler (see
     `run_google_mm`).
2. **Data format**: if the method needs a different shape than the canonical
   `geo, date, Y, Y_counterfactual, treated` long format, add a converter to
   `src/python/data_converters.py` (matching the existing `to_geolift_format` /
   `to_google_mm_format` pattern) rather than reshaping inline in the notebook.
3. **Config**: if the method has tunable hyperparameters, add a section to
   `config/tools.yaml` rather than hardcoding values in the notebook, so it stays
   the single source of truth across the full study and this notebook.
4. **Normalize**: extend `normalize_result()` in the notebook with a branch for the
   new method's raw result shape, mapping it into the common schema above.
5. **Wire in**: add the method to `run_all_tools()`, add a color to `TOOL_COLORS`,
   and it will automatically show up in the forest plots and summary table.
6. **Tests**: add unit tests under `tests/` for any new converter or wrapper logic,
   following the style of `tests/test_data_converters.py` / `tests/test_panel_dgp.py`.
7. **Update this file**: add a subsection under **Method implementations**
   describing the method's mechanism, wrapper location, and config keys, and move
   it out of **Planned methods** below.

## Planned methods (not yet implemented)

- **Staggered Difference-in-Differences (Borusyak-Jaravel-Spiess imputation)** —
  available in CausalPy (`causalpy.experiments.staggered_did.StaggeredDifferenceInDifferences`)
  but deliberately deferred: the current DGP has a single treated geo with one fixed
  `treatment_start` per scenario (no true staggered rollout across geos/time), so the
  BJS imputation estimator degenerates to a single-cohort case that mostly overlaps
  with plain DiD/Panel Regression. Its main unique value — an event-study/dynamic-
  effects view (`att_event_time_`) — isn't exercised by a single-cohort design.
  Revisit if the DGP later adds staggered adoption across geos.

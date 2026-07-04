# Ensemble Roadmap: Assumption-Aware Ensemble for Geo-Lift Analysis

## Status

- **Current phase**: Phase 1 — Deep method understanding + assumption/diagnostic inventory (not started)
- **Last updated**: 2026-07-04
- **What's next**: implement `src/python/assumption_diagnostics.py` scoring functions per method, starting with the DiD pre-period parallel-trends test (highest-value diagnostic identified below).

This document is the living source of truth for the 3-month ensemble roadmap. It is git-tracked and updated in the same PR as the code/notebook change it documents — see "Where this roadmap lives" at the bottom. `geo_model_selection.MD` keeps owning per-method implementation detail; this doc owns the phase plan, decision history, and assumptions log.

## Progress checklist

### Phase 1 (~weeks 1-4): Deep method understanding + assumption/diagnostic inventory
- [ ] `src/python/assumption_diagnostics.py` — DiD/Panel Regression parallel-trends test
- [ ] `src/python/assumption_diagnostics.py` — GeoLift/SDID convex-hull / donor-support score
- [ ] `src/python/assumption_diagnostics.py` — CausalImpact pre-period one-step-ahead fit score
- [ ] `src/python/assumption_diagnostics.py` — Google MM pre-period holdout residual score
- [ ] `tests/test_assumption_diagnostics.py` — validated against A1 (pass) vs A2/A3/A4 (degraded) cases
- [ ] `geo_model_selection.MD` — "Assumptions & Diagnostics" subsection per method
- [ ] New framework's own diagnostic thresholds implemented (`rhat_max: 1.1`, ESS asymmetry decision, `n_divergences` severity bands)
- [ ] Informative-prior research (non-negativity, MMM-informed, hierarchical) validated on null/negative simulation scenarios
- [ ] Notebook: assumption-score section added to `tool_comparison_walkthrough.ipynb`

### Phase 2 (~weeks 5-8): Multi-config sweep tool
- [ ] `src/python/run_sweep.py` — broader parameter grid (donor pool size, noise, pre-period length, treatment magnitude, treated-unit count, seasonality)
- [ ] Result schema extended with Phase 1 assumption-scores
- [ ] `compute_metrics_sweep.py` (or extended `compute_metrics.py`) with audit-style independent recompute
- [ ] `results/sweep/results.jsonl` produced + aggregated

### Phase 3 (~weeks 8-12): Diagnose→fix→refit loop, then assumption-informed weighting
- [ ] 3a: `src/python/remediation.py` — suggestion objects wired to remediation menu below
- [ ] 3a: analyst review step (notebook/CLI) with approve/reject + rationale logging to Decision Log
- [ ] 3a: recompute-vs-refit distinction implemented (inference-only fixes don't trigger a full refit)
- [ ] 3a: validated against known ground truth on A2/A3/A4-style triggered scenarios
- [ ] 3b: `src/python/ensemble.py` — simulation-learned prior + real-time diagnostic/assumption adjustment, combined into a weight per method
- [ ] 3c: held-out validation vs. simple averaging and best-single-method
- [ ] 3c: independent verification pass (remediation claims + weights re-derived on held-out sample)

## Context

The repo runs 6 geo-lift causal methods (GeoLift, Google Matched Markets/TBR, CausalImpact/BSTS, CausalPy DiD, CausalPy Panel Regression, CausalPy SDID — plus CausalPy Bayesian SC in the main study pipeline) as **independent, uncombined** estimators. As of this roadmap's creation there is **no ensemble, weighting, meta-learning, or model-averaging code anywhere** in `src/`, `analysis/`, or `notebooks/` — this is greenfield work.

What already exists and is reused rather than rebuilt:
- Rich per-run diagnostics already captured in `results/raw/results.jsonl`: `rhat_max`, `ess_bulk_min`/`ess_tail_min`, `n_divergences` (Bayesian tools), `r_squared`, `durbin_watson` (Google MM), `p_value` (GeoLift conformal).
- A fair-comparison protocol (`src/python/compute_att.py`) — level-scale CI coverage against `true_att_level`, ATT% normalized by the true counterfactual.
- An **independent-verification pattern** (`analysis/audit_metrics.py`) that recomputes every metric from raw records and diffs against the aggregate — the template for verifying ensemble weighting logic, per the org's data-correctness policy.
- A pedagogical notebook (`notebooks/tool_comparison_walkthrough.ipynb`) and a living per-method doc (`geo_model_selection.MD`).
- Four stress scenarios (A1 baseline, A2 outlier/convex-hull stress, A3 small donor pool, A4 short pre-period) — 4 discrete points, not a sweep.

**Goal**: go from "6 methods run in isolation" to "a ranked, weighted list of methods for a given real advertiser's data," where the weight reflects (a) how well the data satisfies each method's identifying assumption, (b) that method's own fit diagnostics on the data, and (c) how that method has historically performed (from the simulation study) under similar data conditions.

## User-confirmed direction

- **Ensemble output**: a ranked/weighted list of methods (not a single blended point estimate, not a hard method-selector).
- **Weighting basis**: combine (1) simulation-learned performance by scenario profile, (2) per-run diagnostics on the real data, and (3) degree to which the input data satisfies each method's identifying assumption — the centerpiece and most novel part of the design.
- **Deployment target**: undecided — stays a research artifact (notebook + scripts) until the weighting logic is validated.
- **Pacing**: no strict preference — default to roughly even thirds, let Phase 1 findings adjust Phase 2/3 scope.
- **Remediation mode**: every fix is **analyst-approved, not automatic** — the pipeline suggests, a human approves, everything is logged.
- **Remediation scope**: in-scope for this 3-month window, folded into Phase 3 — the most differentiating part of the roadmap.

## Feasibility check: assumption-satisfaction scoring (per method)

| Method | Core assumption | Testable pre-hoc on real data? |
|---|---|---|
| DiD / Panel Regression | Parallel trends (treated vs. control would move together absent treatment) | **Yes** — pre-period trend-divergence test (regress pre-period outcome on time × treated-group interaction; large/significant interaction = violation) |
| GeoLift (augmented SC) / SDID | Donor pool convex hull / adequate support for reconstructing treated unit | **Yes**, partially — check whether treated pre-period series lies within (or near) the convex hull of donor series; augmentation (ridge/regularization) permits controlled extrapolation, so this is a *degree* score, not pass/fail |
| CausalImpact (BSTS) | Control markets predict treated pre-period well (local-level + regression fit) | **Yes** — pre-period one-step-ahead prediction error / R² from the fitted structural model |
| Google MM (TBR) | Linear regression relationship between treated and control markets holds, residuals well-behaved | **Yes** — already partially captured (`r_squared`, `durbin_watson`); extend with pre-period holdout residual checks |

Conclusion: feasible for all 6 methods, with varying rigor. Phase 1's concrete output is a scored diagnostic function per method that runs on any input panel (real or simulated).

## Diagnostics inventory per tool: available today, candidates to add, and what each means

Items marked "(confirm exact field/output in Phase 1)" could not be verified precisely from a sample JSONL record during initial exploration and must be checked against the actual R/Python wrapper output before being relied on.

### CausalPy Bayesian branches (Bayesian SC, DiD-Bayes, Panel Regression-Bayes, SDID)

**Available today** (in `results.jsonl` for every Bayesian posterior row):
- `rhat_max` — worst (max across parameters) Gelman-Rubin statistic across MCMC chains. Measures whether independent chains converged to the same posterior. Above threshold means the sampler likely hasn't converged — the posterior, and therefore the CI, may be unreliable.
- `ess_bulk_min` / `ess_tail_min` — effective sample size (bulk = central mass, tail = extremes) after accounting for autocorrelation between MCMC draws. Low ESS means draws are highly autocorrelated so the nominal draw count carries much less independent information than it suggests. `ess_tail_min` matters most for CI accuracy since CI bounds live in the tails.
- `n_divergences` — count of HMC divergent transitions. Divergences signal the sampler hit a region of the posterior geometry (e.g. a funnel) it couldn't traverse correctly — some region was systematically under- or over-sampled. Non-zero divergences are a correctness red flag even when rhat/ESS look fine.
- `converged` — composite boolean gating rhat/ESS thresholds; retried up to `max_retries` (2) with doubled draws before giving up.

**Candidates to add:**
- **Pre-period prior-predictive check** (run *before* fitting, on the prior alone) — simulate data from the prior with no conditioning on observed data, and check whether the simulated range even covers the observed pre-period target's scale. This catches a mis-scaled prior before it ever touches data — and maps directly onto a bug this codebase already hit (documented in `CLAUDE.md`): default PyMC priors (`Normal(0,50)`, `HalfNormal(1)`) assumed unit-scale data, but real sales data runs in the hundreds-to-thousands, silently shrinking estimates toward zero. Acts as a standing regression guard for any new Bayesian wrapper — run this first, before the posterior check below.
- **Pre-period posterior-predictive check** (run *after* fitting) — simulate from the fitted model back over the pre-treatment period and compare to observed data. Covers two distinct things worth checking separately: (1) a **point-accuracy** flavor — RMSE/MAPE between the posterior predictive mean and observed data, the Bayesian analogue of frequentist R²/RMSE/MAPE; and (2) a **calibration** flavor — does observed data fall inside the model's posterior predictive interval at the nominal rate. A model can pass one while failing the other, so compute both.
- **Prior-sensitivity flag** — re-fit with a mildly perturbed prior scale and compare the posterior mean ATT. Large sensitivity indicates the data isn't informative enough to overwhelm the prior.

### Threshold notes

- **`rhat_max` threshold: 1.1, not 1.01, for this framework.** 1.01 (Vehtari et al. 2021's rank-normalized R-hat) is tuned for clean, well-specified posteriors on simulated data. This roadmap targets real advertiser data — messier (model misspecification, irregular seasonality, promo noise) — which will trip a 1.01 gate for reasons that don't necessarily mean the ATT is untrustworthy. **Decision: `rhat_max: 1.1`** for this framework's own diagnostics, distinct from and not replacing `config/tools.yaml`'s `rhat_pass: 1.01`, which remains the main study's own setting for its already-committed simulated fits.
- **`ess_bulk_min`/`ess_tail_min` relative to sample size**: standard guidance sets an absolute floor of ~400 (summed across chains). Two things to revisit: (1) `ess_tail_min` (200) is currently laxer than `ess_bulk_min` (400), but tail ESS drives CI-bound reliability — this study's primary outcome is coverage, so there's a case for raising `ess_tail_min` to match. (2) thresholds are fixed even though `max_retries` doubles draws — consider scaling with `draws`.
- **`n_divergences` threshold**: not 10% — too lax. Standard practice treats any divergence as a signal to investigate, flagging concern once divergences exceed ~0.5-1% of total post-warmup draws. Recommendation: `>0` = low-severity flag, `>1%` = high-severity, routing to the "increase `target_accept`, tighten priors" remediation. (`target_accept`: NUTS's step-size tuning target during warmup — raising it forces smaller integration steps, more precise in high-curvature posterior regions like funnels or weight-simplex geometry, at the cost of slower sampling.)
- **Why keep granular fields alongside composite `converged`**: `converged` is a pass/fail gate; the remediation menu needs to know *which* diagnostic failed to route to the right fix (divergences → reparameterization, low ESS → more draws, high rhat → more warmup), and the ensemble weighting layer wants graded signal, not just pass/fail.

### Informative priors on expected lift (cross-cutting, Bayesian methods)

Distinct from the diagnostics above — those fix identification/data-quality problems; this changes the prior on the effect itself:
- **Non-negativity / sign-constrained priors** — for campaigns where negative lift is implausible a priori. Risk: cannibalization, ad fatigue, or a genuinely null/negative experiment would be masked. Must be explicit, analyst-approved, logged per experiment — never a default.
- **MMM-informed priors** — an advertiser's marketing-mix model could inform the prior mean/scale. Risk: MMM and geo-experiments can legitimately disagree; too tight a prior risks pulling the answer toward the MMM instead of measuring something new.
- **Priors from previous experiments (hierarchical/empirical Bayes)** — most defensible of the three, needs enough historical experiments to be worth building.

Validate all three specifically on the simulation study's null and negative-effect scenarios before use on real data — this touches the effect estimate directly, materially higher risk than diagnostic-driven remediations.

### Google Matched Markets (TBR / OLS)

**Available today**: `r_squared`, `durbin_watson`.
- `r_squared` — proportion of pre-period variance in the treated market explained by control markets. Low r² undermines TBR's core assumption that controls track the treated market's counterfactual.
- `durbin_watson` — tests residual autocorrelation (near 2 = none; near 0/4 = strong). Autocorrelated residuals mean the reported OLS CI is too narrow.

**Candidates to add:**
- **Pre-period holdout RMSE** — hold out recent pre-period weeks, refit on the rest, check prediction error on held-out weeks. Catches in-sample overfitting that an r²-only check misses.
- **Breusch-Pagan heteroskedasticity test** — tests whether residual variance is constant over time; invalidates the OLS CI formula if it fails.

### GeoLift (Augmented Synthetic Control + conformal inference)

**Available today**: `p_value` (block-conformal inference p-value; recorded but not currently used in FPR/FNR metrics per `CLAUDE.md`).
- `p_value` — distribution-free significance check from permutation gaps, useful because SC point estimates have unusual finite-sample distributions.

**Candidates to add:**
- **Pre-period fit RMSE / MSPE** — how well the synthetic control tracks the treated unit pre-treatment. *(confirm whether augsynth/GeoLift already exposes this internally.)*
- **Residual autocorrelation in the pre-period fit (Durbin-Watson-style)** — computed on treated-minus-synthetic-control residuals. Classical DW significance tables don't strictly apply (conformal inference doesn't assume i.i.d. Gaussian OLS errors), but the statistic itself is informative as a heuristic feeding conformal **block-length** calibration.
- **Ridge augmentation correction magnitude** — size of the bias-correction term relative to the base SC estimate. Large correction means the donor pool's convex hull didn't contain the treated unit.
- **Donor weight concentration** (inverse Herfindahl index) — weights concentrated on 1-2 donors suggest a fragile match.
- **Conformal resolution limit** (minimum achievable p-value given donor pool size) — block/placebo conformal p-values come from a finite number of permutations, so the smallest achievable two-sided p-value is roughly `2 / (number of valid permutations)`. With a small donor pool (e.g. A3's 9 donors), this floor can sit above 0.05 — even a very large true effect can never come back significant. This is a **structural power limit**, not a data-quality problem, and is the most likely explanation for GeoLift's characteristic "wide interval, usually includes zero" behavior. Distinct from block-length miscalibration (fixing block length can widen the interval as easily as narrow it — it corrects calibration, not width).

### CausalImpact (BSTS)

**Available today**: `alpha` (0.05), `nseasons` (7), `niter` (2000) are configuration, not diagnostics. *(confirm exact diagnostic fields in `src/R/run_causalimpact.R` output during Phase 1 — the CausalImpact R package natively computes a posterior tail-area probability that may or may not currently reach `results.jsonl`.)*

**Candidates to add:**
- **Posterior tail-area probability** (native output) — same role as GeoLift's conformal p-value.
- **Pre-period one-step-ahead prediction error** (native to BSTS state-space filtering) — checks whether the local-level + regression structure predicts the treated series well pre-treatment.
- **Residual autocorrelation in one-step-ahead errors (Durbin-Watson-style)** — unlike GeoLift, BSTS's specification implicitly predicts white-noise residuals if correctly specified, so leftover autocorrelation is a direct misspecification signal (missing local trend, unmodeled seasonal period, unstable regression coefficients) — the most "textbook" DW application among these methods.
- **State decomposition sanity check** — are fitted trend/seasonal/regression components stable and non-degenerate (e.g. regression coefficient not collapsing to ~0)?

### CausalPy DiD and Panel Regression — OLS branches

**Available today**: point estimate + CI only. *(confirm during Phase 1 — OLS-branch diagnostic fields were not present in the sample JSONL record inspected, which was a Bayesian row.)*

**Candidates to add:**
- **Pre-period parallel-trends test** — regress pre-period outcome on time × treated-group interaction; large/significant interaction = violation. The direct, textbook test of DiD's core identifying assumption, and the single highest-value diagnostic to add across the whole roadmap.
- **Durbin-Watson / heteroskedasticity checks** — same rationale as Google MM's OLS diagnostics.
- **Anticipation-effect check** — does the pre-treatment window show a trend break right before treatment start?

### SDID (Synthetic Difference-in-Differences, Bayesian only)

**Available today**: same Bayesian MCMC diagnostics as the CausalPy Bayesian branches, plus the note in `geo_model_selection.MD` that weight-simplex geometry is the primary non-convergence driver.

**Candidates to add:**
- **Unit weight (omega) concentration** — effective number of control units actually used (inverse Herfindahl index).
- **Time weight (lambda) concentration** — effective number of pre-periods used; heavy concentration suggests the reweighted parallel-trends assumption is only satisfied locally in time.
- **Pre-treatment fit RMSE** under the fitted (omega, lambda) weights.

## Remediation menu per method: diagnostic failure → tunable fix

Don't just run a method once — when a diagnostic flags a problem, identify why, apply a targeted fix, and refeed the corrected setup back into the model. **Every fix is analyst-approved, not automatic** — the pipeline suggests, a human reviews and approves before it's applied and the model is refit (or recomputed — see the recompute-vs-refit note in Phase 3a), and the fix, rationale, and effect get logged.

### DiD / Panel Regression

| Diagnostic failure | Likely cause | Suggested fix | Note |
|---|---|---|---|
| Parallel-trends test fails, driven by a subset of controls | A few control geos structurally diverge pre-period | Prune those geos from the control set, identified by per-geo pre-trend divergence | Tunable: divergence threshold, guardrail on minimum remaining controls |
| Parallel-trends test fails broadly, smooth/secular divergence | Genuine differential trend | Add geo-specific linear time trends ("trend-adjusted DiD") | **Changes the identifying assumption** — logged as an assumption change, not a free fix |
| Known event coincides with treatment timing in some geos | Confound correlated with treatment start | Add event-time covariates/dummies, or exclude the affected period | Requires independently-confirmed event (e.g. promo calendar), not inferred from data alone |
| Trend break right at/before treatment start | Anticipation effect | Shift post-period start later, or add a blackout buffer | |
| Durbin-Watson / heteroskedasticity flagged | Residual structure violates OLS SE assumptions | Switch to cluster-robust (by geo) or HAC standard errors | Pure inference-parameter change, no data touched, lowest-risk |
| One-off spike in a single geo-day | Data artifact / outlier | Winsorize or exclude that geo-day, explicitly logged | |
| Trends parallel in logs but not levels | Multiplicative dynamics | Refit on log-transformed outcome | |

### GeoLift (Augmented Synthetic Control)

| Diagnostic failure | Likely cause | Suggested fix | Note |
|---|---|---|---|
| Large ridge-augmentation correction (outside donor convex hull) | Donor pool lacks similar-enough geos | Expand candidate donor pool if available | If not, surface the correction magnitude explicitly rather than silently trusting it |
| Donor weights concentrated on 1-2 donors | Fragile match | Increase ridge regularization, or cap max weight per donor | Tunable: lambda, max-weight cap |
| Poor pre-period fit (high MSPE) | Weak donor pool, or contamination | Check for contaminated donor first; else lengthen pre-period matching window | |
| Structural break/outlier in treated unit's own pre-period | One-off event | Exclude/adjust that period in the weight-fitting window | Changes what "pre-period" means — logged explicitly |
| Donor market has its own idiosyncratic shock | Contaminated control | Remove that donor | Requires analyst confirmation the shock is real — never automatic |
| Conformal p-value unstable, or pre-period residual autocorrelation (DW-style) far from 2 | Block length mismatched to serial dependence | Tune conformal block length | DW check is the earlier warning sign. **Fixing block length can widen the interval as easily as narrow it** — doesn't resolve a "CI always includes zero" complaint |
| Wide interval including zero despite plausible point estimate; resolution-limit diagnostic shows p-value floor above target alpha | Structural power limit — too few valid permutations for this pool size | Expand donor pool if possible; else report the resolution ceiling explicitly | **Different failure mode than block-length miscalibration — not fixed by tuning block length** |

### CausalImpact (BSTS)

| Diagnostic failure | Likely cause | Suggested fix | Note |
|---|---|---|---|
| Weak pre-period one-step-ahead prediction | Control markets don't predict treated market well | Reselect covariate markets, tune spike-and-slab prior inclusion probability | |
| Control market has its own event during the study | Contaminated covariate | Remove that market | Same "confirm the event is real" requirement as GeoLift |
| Seasonal component misfit | Wrong `nseasons`, unmodeled holidays | Adjust `nseasons`, add holiday/promo regressors | |
| Structural break within pre-period | Regime change mid pre-period | Truncate training window to start after the break | |
| Residual autocorrelation in one-step-ahead errors (DW-style) far from 2 | State-space spec hasn't captured temporal structure | Investigate jointly with seasonal-misfit/structural-break rows; adjust `nseasons`, switch to local-linear-trend, or respecify regression | BSTS predicts white-noise residuals if correctly specified — a direct misspecification signal |
| Non-stationary residual variance | Multiplicative dynamics | Log-transform outcome before fitting | |
| Low effective sample size in posterior | Sampler under-iterating | Increase `niter` | Pure inference-parameter change |

### Google Matched Markets (TBR)

| Diagnostic failure | Likely cause | Suggested fix | Note |
|---|---|---|---|
| Low r² | Poor market pairing | Re-run market-pair selection with larger/different candidate pool | |
| Durbin-Watson far from 2 | Autocorrelated residuals | **Two-tier**: (1) recompute CI with HAC/Newey-West SEs — no refit, point estimate stays unbiased; (2) if still wide/unstable, respecify with an autoregressive term and **refit** | Tier 1 inference-only, lowest risk. Tier 2 changes specification, requires genuine refit |
| Heteroskedasticity | Non-constant residual variance | Use robust (HC) standard errors | Pure inference-parameter change, no refit |
| Structural break in a control market | Regime change | Shorten training window, or drop that market | |
| Residual post-treatment effect bleeding into "pre" | Cooldown contamination | Toggle existing `use_cooldown` config flag | Already a config knob |

### SDID

| Diagnostic failure | Likely cause | Suggested fix | Note |
|---|---|---|---|
| Unit weight (omega) concentration | Fragile donor match | Increase omega regularization (`sigma_omega`) | Mirrors GeoLift's donor-concentration fix |
| Time weight (lambda) concentration on a narrow pre-window | Only a few pre-periods resemble post-period dynamics | Adjust lambda regularization / floor weight | |
| Contaminated donor | Same as SC/GeoLift | Remove the donor | Same analyst-confirmation requirement |
| MCMC divergences from weight-simplex geometry | Known engineering issue (`geo_model_selection.MD`) | Increase warmup/`target_accept`, tighten priors | Already partially addressed in the existing SDID wrapper |

### Risk tiers

**(1) inference-only** (SE type, MCMC settings — same data, different statistics, no refit needed), **(2) window/transform** (truncating periods, log-transforming, respecifying with an AR term — changes what enters the fit but preserves all units, requires refit), **(3) unit removal** (dropping a geo/donor — changes *which units* are compared, highest risk, directly affects external validity). Tier 3 fixes require the strongest justification and an independently-confirmed cause — never a data-pattern-only inference.

## Phase 1 (~weeks 1-4): Deep method understanding + assumption/diagnostic inventory

1. Core identifying assumption(s) stated precisely per method.
2. Existing diagnostics already in `results.jsonl` mapped explicitly (done above; confirm the flagged unknowns).
3. New assumption-satisfaction scoring function per method family, in `src/python/assumption_diagnostics.py`, taking a canonical-format panel and returning a score/flag — not yet wired into any pipeline.
4. Connect assumption violation to how it manifests in A2/A3/A4 — first sanity check for the new scoring functions.
5. Implement this framework's own diagnostic thresholds (`rhat_max: 1.1`, ESS asymmetry decision, `n_divergences` severity bands) — documented with rationale in the Decision Log below.
6. Research and validate informative-prior options against null/negative simulation scenarios before considering use on real data.

Outputs: `geo_model_selection.MD` "Assumptions & Diagnostics" subsections; `src/python/assumption_diagnostics.py` + `tests/test_assumption_diagnostics.py`; notebook extension showing assumption scores alongside forest-plot results.

## Phase 2 (~weeks 5-8): Multi-config sweep tool

New orchestration script `src/python/run_sweep.py`, reusing `run_tools.py`'s tool-calling logic, `data_converters.py`, and `compute_att.py`, running all methods across a broader parameter grid (donor pool size, noise level, pre-period length, treatment magnitude, treated-unit count, seasonality strength) via `panel_dgp.py` for speed, spot-checked against `generate_panels.R`. Extend the result schema with Phase 1 assumption-scores. New metric-computation logic gets an `audit_metrics.py`-style independent recompute before being trusted. Output: `results/sweep/results.jsonl` + aggregated metrics — Phase 3's training set of (config, diagnostics, assumption-scores, actual error) tuples.

## Phase 3 (~weeks 8-12): Diagnose→fix→refit loop, then assumption-informed weighting

### 3a. Analyst-approved diagnose→fix→refit loop

Wire each diagnostic to its remediation menu entry as a structured suggestion object: `{method, diagnostic_failed, likely_cause, suggested_fix, risk_tier, expected_effect}`. Build an analyst review step (notebook/CLI confirmation is sufficient at this stage) that surfaces each suggestion, requires explicit approval, and logs the decision to the Decision Log. On approval, apply the fix and re-run diagnostics, showing a before/after comparison. Not every fix needs a full refit — inference-only fixes (e.g. Durbin-Watson tier-1) only recompute a derived statistic; window/transform and unit-removal fixes require a genuine refit. **Validate the loop on the simulation study first**: for scenarios designed to trigger a specific diagnostic failure (e.g. A2 for convex-hull violations), confirm the suggested fix moves the estimate closer to `true_att_level` on average — not just that the diagnostic value improves. Tier-3 fixes get a stricter validation bar.

### 3b. Assumption+diagnostic-informed ensemble weighting

Applied to the (possibly remediated) results from 3a: combine (a) a simulation-learned prior (expected error/coverage per method as a function of panel characteristics, from Phase 2's sweep) with (b) real-time adjustment (the method's own fit diagnostics + Phase 1 assumption score on the actual input data) into one weight per method, e.g. via softmax over a combined score — producing the ranked/weighted method list.

### 3c. Validation and independent verification

Validate on held-out simulation iterations never used to fit the weighting — confirm the weighted ranking improves calibration/bias over simple averaging and best-single-method. Independent verification: a second pass re-derives both the remediation loop's before/after accuracy claims and the weights/ranking on a held-out sample and confirms they match.

## Key files

- `ENSEMBLE_ROADMAP.md` — this document.
- `geo_model_selection.MD` — extend with per-method assumptions/diagnostics.
- `src/python/assumption_diagnostics.py`, `tests/test_assumption_diagnostics.py` — new.
- `src/python/run_sweep.py` (Phase 2) — new, reusing `data_converters.py`, `compute_att.py`.
- `compute_metrics_sweep.py` or extended `compute_metrics.py` — new/extend.
- `src/python/remediation.py` (Phase 3a) — new.
- `src/python/ensemble.py` (Phase 3b) — new.
- `notebooks/tool_comparison_walkthrough.ipynb` — extend with assumption-score and ensemble sections.
- `config/tools.yaml` — extend with an `ensemble:` section for weighting hyperparameters.

## Verification

- Phase 1: unit tests for each assumption-scoring function against known A1 (should pass) vs. A2/A3/A4 (should show degraded scores) cases; visual sanity check in the notebook.
- Phase 2: `make smoke`-style check that sweep output is well-formed; independent recompute of any new aggregate metrics.
- Phase 3a: on scenarios designed to trigger a specific diagnostic, confirm the suggested fix moves the estimate closer to `true_att_level` on average — diagnostic improvement alone isn't sufficient evidence.
- Phase 3b/3c: held-out validation vs. individual methods and simple averaging; independent re-derivation of remediation claims and weights on a held-out sample; explicit Assumptions Log entry for every combination rule and approved fix.

## Decision Log

- **2026-07-04**: Ensemble output will be a ranked/weighted list of methods, not a single blended point estimate or a hard method-selector.
- **2026-07-04**: Remediation fixes are analyst-approved, never automatic — every suggestion requires explicit human sign-off before being applied and refit, logged with rationale.
- **2026-07-04**: The diagnose→fix→refit loop is in-scope for this 3-month window (folded into Phase 3), not deferred to a later stretch phase — identified as the roadmap's most differentiating feature.
- **2026-07-04**: This framework's own `rhat_max` gate is **1.1**, not the main study's `rhat_pass: 1.01` in `config/tools.yaml`. Rationale: this roadmap targets real, messier advertiser data rather than the clean simulated 32,000-fit study; `config/tools.yaml` is left untouched.
- **2026-07-04**: Roadmap doc lives at `ENSEMBLE_ROADMAP.md` (repo root), matching the existing `CLAUDE.md` / `geo_model_selection.MD` convention rather than introducing a `docs/` directory.

## Assumptions Log

- **2026-07-04**: `ess_tail_min`/`ess_bulk_min` and `n_divergences` severity bands are flagged as open implementation decisions for Phase 1 (see "Threshold notes" above) — not yet finalized values, only directional recommendations (raise `ess_tail_min` toward 400; treat `n_divergences > 0` as low-severity, `>1%` as high-severity).
- **2026-07-04**: Informative priors on expected lift (non-negativity, MMM-informed, hierarchical) are treated as a first-class modeling choice requiring null/negative-scenario validation before use — not a default for any Bayesian method.
- **2026-07-04**: GeoLift's Durbin-Watson-style residual check is descriptive/heuristic, not a formal hypothesis test — conformal inference doesn't rely on the i.i.d. Gaussian OLS assumptions the classical DW critical-value tables require.
- **2026-07-04**: GeoLift's "wide CI, usually includes zero" behavior is attributed primarily to a structural conformal resolution limit (donor-pool-size-bounded permutation count), not to block-length miscalibration — this is a hypothesis carried into Phase 1 to be checked against the sweep data in Phase 2, not yet empirically confirmed on this codebase's own results.

## Where this roadmap lives, and how we keep it current

- **Location**: `ENSEMBLE_ROADMAP.md` at the repo root, alongside `CLAUDE.md` and `geo_model_selection.MD`. Git-tracked, so every update goes through normal PR/review — the audit trail the org's data-correctness policy calls for.
- **Update cadence**: update this doc in the *same PR* as the code/notebook change it documents — tick the relevant Progress checklist box and add a Decision/Assumptions Log entry in that PR, not as a follow-up. This is what stops the roadmap from drifting out of sync with what's actually built.
- **Division of labor**: `geo_model_selection.MD` keeps owning per-method implementation detail; this doc owns the phase plan, decision history, and assumptions log. Each links to the other rather than duplicating content.

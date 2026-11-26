# Employee attrition prediction — Claude's working plan

**Status:** Planning session. Reconnaissance, EDA, and five candidate feature tables are built and verified by running the scripts. No model has been trained yet — this file reasons about which feature-set candidate is most promising for the next step, as instructed.

**Fixed model:** classic `sklearn.ensemble.GradientBoostingClassifier`. Other model families (e.g. LightGBM, XGBoost, RandomForest, Logistic Regression) will later be run only as benchmarks for context, not as replacements for the primary model.

This file is maintained live by me while working, so the user can check in and redirect at any point.

---

## 0. Prior work review (Codex/GPT-6)

The repo already contained `attrition_ml_plan.md`, `scripts/eda.py`, and `scripts/feature_variants.py` from an earlier session with Codex (GPT-6). I reviewed and **ran both scripts from scratch** (outputs hadn't actually been generated yet — `reports/` and `data/` didn't exist) to verify correctness rather than trust the plan's prose.

Verified correct:
- Row/column counts (1,470 rows, 35 columns), target balance (83.9% No / 16.1% Yes), zero missing values, zero duplicate rows — all confirmed by rerunning.
- Constant columns (`EmployeeCount`, `StandardHours`, `Over18`) and the identifier column (`EmployeeNumber`) correctly detected and excluded.
- Per-category attrition-rate tables are directionally correct and match well-known patterns in this public IBM HR dataset (e.g. `OverTime=Yes` → 30.5% attrition vs 10.4% for No; `Sales Representative` role → 39.8%; single marital status 25.5% vs married 12.5%; `StockOptionLevel=0` → 24.4%). These are sanity-check anchors I reused below.
- `feature_variants.py` correctly produces three leakage-free, target-separated CSVs (baseline one-hot, tenure-engineered, integer-coded) with no duplicate columns and the target re-attached only at export. Ran clean, counts match the plan's claims (51 / 55 / 30 features).
- The plan correctly flags that one-hot levels are fit on the full file for inspection convenience and must be refit per training fold during real evaluation — important, kept this requirement.

One gap for this exact engagement: the prior plan was written model-agnostically but its feature prep (one-hot, integer codes) happens to be exactly what's needed for classic `GradientBoostingClassifier` specifically (no native categorical support), which is now the confirmed fixed model. So Codex's encoding choices are directly usable, not just "a reasonable default."

Verdict: **Codex's baseline work is sound and I built on top of it rather than redoing it.**

---

## 1. What I added

Two scripts, run and verified (outputs under `reports/eda/` and `data/feature_variants/`):

### `scripts/eda_supplement.py`
Fills two gaps the first EDA pass didn't cover:
- `numeric_target_correlation.csv` — linear correlation of every numeric column with the binary target. Top signals: `TotalWorkingYears` (-0.171), `JobLevel` (-0.169), `YearsInCurrentRole` (-0.161), `MonthlyIncome` (-0.160), `Age` (-0.159), `YearsWithCurrManager` (-0.156), `StockOptionLevel` (-0.137). All negative, i.e. more tenure/seniority/income/stock → less attrition, consistent with the category-rate tables.
- `numeric_multicollinearity_pairs.csv` — numeric pairs with |corr| ≥ 0.6. Notable: `JobLevel`/`MonthlyIncome` = 0.95, `JobLevel`/`TotalWorkingYears` = 0.78, `PercentSalaryHike`/`PerformanceRating` = 0.77, and a tenure cluster (`YearsAtCompany`, `YearsWithCurrManager`, `YearsInCurrentRole`, `YearsSinceLastPromotion`) all correlated 0.6–0.77 with each other.

Reasoning note: tree-based GBMs are fairly robust to multicollinearity for raw predictive accuracy (splits just get "shared" between correlated features), so this isn't expected to be a large accuracy lever. It mainly matters for (a) feature-importance interpretability and (b) a controlled comparison candidate, which is why it's offered as a variant rather than baked into the main recommendation.

### `scripts/feature_variants_v2.py`
Two more candidate tables, chosen because they're standard HR-analytics feature-engineering moves not yet covered by v1:
- **`composite_ratios_onehot`** — adds `SatisfactionIndex` (mean of the four satisfaction/WLB ratings), `PromotionStagnationRatio` (`YearsSinceLastPromotion / YearsAtCompany`), and `JobHoppingRate` (`NumCompaniesWorked / TotalWorkingYears`), on top of the plain baseline. Raw columns are kept alongside so the model can decide if the composites add anything.
- **`multicollinearity_reduced_onehot`** — baseline one-hot with one member of each highly-correlated numeric pair removed (keeping whichever correlates more strongly with the target). This isolates whether trimming collinearity changes accuracy at all, since classic `GradientBoostingClassifier` has no built-in regularization against redundant features beyond what `max_features`/shrinkage provide incidentally.

All five variants (3 from Codex, 2 new) are leakage-free: target excluded during feature construction, reattached only at export, no `EmployeeNumber`/constant columns, no duplicate feature names.

---

## 2. Candidate feature sets (summary table)

| Variant | Features | Encoding | Rationale |
|---|---|---|---|
| `baseline_onehot` | 51 | one-hot nominal, raw numeric | Simplest, safest first candidate |
| `tenure_engineered_onehot` | 55 | one-hot + 3 tenure-derived cols | Tests whether tenure breakdowns help beyond raw tenure fields |
| `nominal_integer_codes` | 30 | label-encoded nominal (comparison only) | Checks cost of arbitrary category ordering vs one-hot |
| `composite_ratios_onehot` | 54 | one-hot + satisfaction index + 2 ratios | Tests standard HR composite/ratio engineering |
| `multicollinearity_reduced_onehot` | 46 | one-hot, 5 redundant numeric cols dropped | Tests whether trimming collinearity changes accuracy/interpretability |

---

## 3. Reasoning: which combination looks most promising (pre-training judgment)

No model has been trained — this is informed reasoning from EDA only, as instructed. My expectation, in priority order for the next step:

1. **Start with `baseline_onehot`.** It's the lowest-risk candidate (no engineered assumptions), and for a 1,470-row / ~50-column one-hot table, classic `GradientBoostingClassifier` should train in seconds — there's no cost to using it as the control everyone else is compared against.
2. **`composite_ratios_onehot` is the most likely candidate to actually beat baseline.** `OverTime`, `JobSatisfaction`-family columns, and tenure/promotion fields are among the strongest univariate signals found in both EDA passes; a composite satisfaction index and a promotion-stagnation ratio compress correlated signal into fewer, denser-information splits, which historically helps small-sample GBMs more than one-hot sparsity does. This is a judgment call, not a proven result — must be confirmed in validation.
3. **`tenure_engineered_onehot` is a reasonable second comparison** but has more redundancy risk (its new columns are near-linear combinations of existing tenure fields already in the table), so I'd expect it to land close to baseline rather than clearly above it.
4. **`multicollinearity_reduced_onehot` is expected to perform about the same as baseline** on raw accuracy (trees tolerate collinearity well) but should be kept as the candidate to use if feature-importance interpretability matters for the write-up.
5. **`nominal_integer_codes` is the one candidate I'd expect to underperform**, specifically on nominal (unordered) columns like `JobRole`/`Department`/`MaritalStatus` where label-encoding imposes a fake numeric order (e.g. `JobRole` codes 0–8 alphabetically) that classic `GradientBoostingClassifier`'s single-feature threshold splits can exploit in spurious ways. Kept only as the "why not to do this" comparison baseline, as Codex's plan already noted.

**Working recommendation for the next phase:** train classic `GradientBoostingClassifier` on `baseline_onehot` and `composite_ratios_onehot` first, under the same stratified CV folds, and treat the other three as secondary/ablation comparisons rather than co-equal candidates. This keeps the first real training pass small and focused instead of a six-way sweep.

---

## 4. Evaluation plan for the next phase (not yet executed)

Carried over from Codex's plan, still correct and unchanged:
- Stratified train/validation split or stratified k-fold CV, same folds reused across every feature candidate for a fair comparison.
- Metrics: accuracy (contextualized against the 83.9% majority-class baseline — accuracy alone is not meaningful here), precision/recall/F1/PR-AUC/ROC-AUC on the `Yes` class, and a confusion matrix.
- Decision threshold chosen deliberately (business trade-off between missed attrition and false alarms), not assumed to be 0.5.
- No class-weighting/resampling selected yet — evaluate the plain classifier first, then decide if imbalance handling is actually needed.
- Benchmark models (LightGBM/XGBoost/RandomForest/LogReg) are run afterward, same folds, same metrics, purely to contextualize how much headroom classic GBM is leaving on the table — not to replace it.

---

## 5. Files

- `attrition_ml_plan.md` — Codex (GPT-6)'s original plan; kept as-is, not overwritten.
- `claude_ml_plan.md` — this file.
- `scripts/eda.py`, `scripts/feature_variants.py` — Codex's scripts (verified, unmodified).
- `scripts/eda_supplement.py` — target-correlation ranking + multicollinearity pairs (new).
- `scripts/feature_variants_v2.py` — composite/ratio and multicollinearity-reduced candidates (new).
- `reports/eda/` — all EDA output CSVs (regenerate with `python scripts/eda.py && python scripts/eda_supplement.py`).
- `data/feature_variants/` — all five candidate feature tables (regenerate with `python scripts/feature_variants.py && python scripts/feature_variants_v2.py`).

---

*Maintained by Claude (Sonnet 5).*

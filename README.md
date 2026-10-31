# Exploratory Topics in AI · ML pipeline (COMPAS two-year recidivism)

Individual repository for the practical classes of *Exploratory Topics in Artificial Intelligence* (NOVA IMS): a configurable ML pipeline, run from the terminal, built up week by week.

## Overview

The pipeline predicts **`two_year_recid`**: will a defendant be rearrested within two years? The data is the COMPAS dataset published by ProPublica in 2016. COMPAS is a commercial risk score (1–10) used by courts in Broward County, Florida, and ProPublica found that Black defendants who did **not** reoffend were flagged as high risk about twice as often as white defendants who didn't.

So the project has two questions:
1. **How well can we predict reoffending** from the case facts (age, sex, prior and juvenile offences, charge degree)?
2. **Is the model equally wrong for everyone?** `race` is never a feature: it's kept aside only to audit the false positive rate by group. COMPAS's own score (`decile_score`, `score_text`) is kept only for comparison.

## Repository structure

```
config.yaml            every decision: data, cleaning rules, preprocessing, CV + metrics, model, tuning, output
main.py                one run = clean → split → CV (+ nested CV tuning) → reports → scoreboard row
src/
  data.py              load_config(), load_data()
  preprocessing.py     cleaning rules, missingness flags, engineered features, dev/test split, ColumnTransformer
  model.py             model registry (_MODELS), build_pipeline(), VoteSelector (feature selection)
  evaluate.py          scorers, CV with out-of-fold probabilities, reports, fairness, corrected paired t-test
  tuning.py            Optuna tuning, nested CV, tuning report
  results.py           save_scores() (the scoreboard), save_run() (a full text report per run)
data/                  compas_two_year_recidivism.csv (raw)
results/               runs.csv (the scoreboard) + one full report per run
notebooks/             one notebook per week (below); they import the pipeline code from src/
```

| Week | Notebook |
|---|---|
| W2 | [week02_baseline.ipynb](notebooks/week02_baseline.ipynb): the naive baseline and the first fairness check |
| W3 | [week03_eda_and_preprocessing.ipynb](notebooks/week03_eda_and_preprocessing.ipynb): EDA diagnosis, verdict table, cleaning recipe, encoder × scaler grid |
| W4 | [week04_cross_validation.ipynb](notebooks/week04_cross_validation.ipynb): locked test set, holdout vs CV, KNN imputer challenge |
| W5 | [week05_hyperparameter_tuning.ipynb](notebooks/week05_hyperparameter_tuning.ipynb): Optuna, nested CV, tuning table |
| W6 | [week06_ensembles.ipynb](notebooks/week06_ensembles.ipynb): random forest, oblique RF, AdaBoost, feature engineering |
| W7 | [week07_boosting_and_metrics.ipynb](notebooks/week07_boosting_and_metrics.ipynb): gradient boosting, 8 metrics, scoreboard, feature selection |

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python main.py                                  # the model in config.yaml (gradient boosting), tuned
python main.py --no-tuning                      # quick check: default hyperparameters only
python main.py --model random_forest            # any model; its params come from model.presets
python main.py --model adaboost --trials 5      # fewer Optuna trials while testing
```

Every run prints all metrics, adds one row to `results/runs.csv` and writes a full report (per-fold tables, tuning, confusion matrix, fairness) to `results/<run>_<model>.txt`. The locked test set is never used.

## Pipeline progress

| Week | What changed in the pipeline, and why |
|---|---|
| **W2** | Baseline: `main.py` + `config.yaml` + `src/` (data, preprocessing, model, evaluate, results). Missing values dropped, categories one-hot encoded as they are, logistic regression on one train/test split, false positive rate by race vs COMPAS. First change: a decision tree as an alternative model. |
| **W3** | EDA → cleaning rules in `config.yaml → diagnostics`: placeholder tokens (`-`, `?`, …) and domain-rule violations become NaN, spellings canonicalised, 72 duplicates and 3 redundant columns dropped. Preprocessing as a leak-safe `ColumnTransformer`: imputation matched to the missingness mechanism (+ `_was_missing` flags for the MNAR columns), target encoding, robust scaling. Every row can now be predicted. |
| **W4** | Honest evaluation: a **locked test set** (20%, stratified, seed 42) and **stratified 5-fold CV of the whole pipeline** on the development set; dummy and random forest models; train–validation gap reported. Challenge: `imputation.numeric_strategy: "knn"` option (scale, then KNN-impute). |
| **W5** | **Hyperparameter tuning** with Optuna (seeded TPE, 30 trials, 5 inner folds) and **nested CV** for the honest score; search spaces in `config.yaml` for the decision tree, logistic regression (`C`) and random forest; tuning report with the optimism check. |
| **W6** | **Ensembles:** `oblique_random_forest()` and `adaboost()` in `_MODELS`, with search spaces. Challenge: `add_engineered_features()` (`priors_per_adult_year`, `has_juvenile_record`, `young_repeat_offender`), switched on with `feature_engineering.enabled` (off: no significant gain). |
| **W7** | **Boosting + evaluation with probabilities:** `gradient_boosting`, `hist_gradient_boosting`, `naive_bayes` models with search spaces; **8 metrics** (`cv.metrics`) and **one selection metric** (`cv.selection_metric: roc_auc`) for tuning and ranking; CV returns **out-of-fold probabilities** (confusion matrix and fairness report computed from them); no-model floor on the same folds; the **scoreboard** `results/runs.csv`; corrected paired t-test. Part B: optional `VoteSelector` feature-selection step (`feature_selection` in `config.yaml`). Command-line overrides `--model`, `--no-tuning`, `--trials`. |

## Preprocessing decisions

From the week 3 diagnosis ([notebook](notebooks/week03_eda_and_preprocessing.ipynb)). Missingness was tested with chi-square + Cramér's V of each column's missingness flag against the observed categorical columns (the target is left out, so the label can't steer the cleaning).

| Column | What was wrong | Mechanism | What is done (and why) |
|---|---|---|---|
| `age` | 2.0% missing; 9 impossible values (−3, 5) | MCAR (V = 0.03); domain rule 18–100 | invalid → NaN, then **median**; no pattern, so a simple fill loses nothing |
| `juv_fel_count` | 3.0% missing; 5 negative counts | MCAR (V = 0.05); domain rule ≥ 0 | invalid → NaN, then **median** |
| `priors_count` | 5.8% missing + `-` placeholders (6.9% in total); loads as text; values 250 and 500 | **MNAR** (V = 0.36 with `age_cat`); domain rule 0–60 | coerced to a number, invalid → NaN, **median + `priors_count_was_missing` flag**: whether it's missing carries information |
| `c_charge_degree` | 3.2% missing; 6 spellings (`F`, `f`, `Felony`, …) | **MNAR** (V = 0.35 with `age_cat`) | canonicalised to `F`/`M`, **most frequent + `c_charge_degree_was_missing` flag** |
| `sex` | 9 spellings (`Male`, ` Male`, `MALE`, `?`, …); 1.5% missing with placeholders | MCAR (V < 0.01) | canonicalised, `?` → NaN, **most frequent** |
| `race` | `?` / `-` placeholders (2%) | MCAR | canonicalised; **never a feature**, only used for the fairness report (unknown → "unknown") |
| `decile_score` | 6 values outside 1–10 (0, 15, 23) | domain rule | → NaN; **not a feature**, only used to compare with COMPAS |
| `prior_offenses`, `age_in_months` | exact copies of `priors_count` and 12 × `age` (r = 1.00) | redundant | **dropped** |
| `juvenile_total` | sum of the three juvenile counts (infinite VIF) | redundant | **dropped** |
| duplicates | 72 exact duplicate rows = the 72 repeated `id`s | duplicates | dropped from training data only (`drop_duplicate_rows()`), before the split |
| `age_cat` vs `age` | 6 people labelled "Less than 25" aged 51–66 (challenge) | inconsistency between columns | kept for now (both are features, `age` is the precise one); candidate rule: recompute `age_cat` from `age` |

Encoding and scaling: the 16 encoder × scaler pairs were within 0.004 accuracy of each other (logistic regression, 15 repeated splits). **Target encoding + robust scaler** was chosen: tied for best, and robust to the long tail of `priors_count`. Everything that is learned (medians, encodings, scaling) is fitted inside the `Pipeline`, on training rows only.

## Model evaluation

### W2 · Baseline (one split, rows with missing values dropped)

| Model | Train accuracy | Test accuracy | Gap |
|---|---|---|---|
| Logistic regression | 0.671 | 0.679 | −0.009 |
| Decision tree (default) | 0.824 | 0.637 | +0.186 |

15% of the rows are thrown away. The default tree overfits. **Fairness:** among people who did not reoffend, logistic regression flags 29% of African-American and 15% of Caucasian defendants (COMPAS: 45% vs 24% on the same rows). The model is less aggressive than COMPAS, but the gap between groups is the same, even without `race` as a feature.

### W3 · Preprocessing vs the baseline

On the same split, the week 3 recipe scores about the same as week 2 (LR 0.658 vs 0.666), but week 2 can only predict **1,217 of 1,443** test people (it drops anyone with a missing value) and is scored on those easier, complete rows. The new recipe predicts everyone and runs unchanged on new data. One split is too noisy to rank models that close, so week 4 switches to cross-validation.

### W4 · Holdout vs cross-validation

Development set: 5,771 rows; 1,443 test rows locked away. Holdout = one 80/20 split of the development set, repeated with 30 seeds.

| Model | Holdout accuracy (1 split) | Holdout range (30 seeds) | CV accuracy (mean ± std) | CV train–val gap |
|---|---|---|---|---|
| Dummy | 0.549 | 0.549 – 0.549 | 0.549 ± 0.000 | −0.000 |
| Logistic regression | 0.675 | 0.655 – 0.701 | 0.672 ± 0.013 | +0.003 |
| Decision tree | 0.611 | 0.566 – 0.627 | 0.611 ± 0.015 | +0.084 |
| Random forest | 0.653 | 0.616 – 0.666 | 0.652 ± 0.019 | +0.081 |

I trust the **CV mean ± std**: every row is validated once, and the std shows the uncertainty a single split hides. Depending only on which 20% is held out, logistic regression can score anywhere from 0.655 to 0.701. The week 2–3 conclusion **still holds**: logistic regression is the best model, and the default tree and forest overfit (gap +0.08). The tree's problem is its default hyperparameters, not the model family.

**Challenge, KNN imputer vs median** (same folds, corrected paired t-test): logistic regression −0.001 (p = 0.77), random forest −0.003 (p = 0.49), decision tree −0.015 (0/5 folds, p = 0.07). KNN never helps: only ~3% of numeric values are missing, and the MNAR columns already have their flags. **The median stays** in `config.yaml`; KNN remains available as an option.

### W5 · Hyperparameter tuning

Optuna (TPE, seed 42), 30 trials, each scored by 5-fold CV of the whole pipeline on the development set. Nested CV: 5 outer folds × 5 inner folds. Final hyperparameters: tuned once on all development rows.

| Model | Default: CV mean ± std | Tuned: nested CV mean ± std | Tuning score (best trial) | Optimism | Chosen hyperparameters |
|---|---|---|---|---|---|
| Decision tree | 0.611 ± 0.015 | 0.675 ± 0.020 | 0.680 | −0.000 | max_depth 9, min_samples_leaf 101, gini |
| Logistic regression | 0.672 ± 0.013 | 0.673 ± 0.016 | 0.678 | +0.002 | C 0.072 |
| Random forest | 0.652 ± 0.019 | 0.678 ± 0.014 | 0.683 | +0.004 | max_depth 22, min_samples_leaf 42, max_features 0.5 |

The **decision tree gains the most** (+0.064, well above its fold std): a bounded depth and large leaves close its overfitting gap (+0.084 → +0.009). The **random forest** gains +0.026 for the same reason. **Logistic regression gains nothing**: it wasn't overfitting, and its limit is the linear boundary. Tuning changed the ranking: the three models are now within 0.005, and the corrected test separates none of them. I report the **nested** number (e.g. random forest 0.678 ± 0.014), never the best trial's score, which is optimistic.

### W6 · Ensembles

| Model | Default: CV mean ± std (gap) | Tuned: nested CV mean ± std (gap) | Tuning score (best trial) | Chosen hyperparameters |
|---|---|---|---|---|
| Logistic regression | 0.672 ± 0.013 (+0.003) | — | — | — |
| Decision tree | 0.611 ± 0.015 (+0.084) | 0.675 ± 0.020 (+0.009) | 0.680 | max_depth 9, min_samples_leaf 101, gini |
| Random forest | 0.652 ± 0.019 (+0.081) | 0.678 ± 0.014 (+0.011) | 0.683 | max_depth 22, min_samples_leaf 42, max_features 0.5 |
| Oblique random forest | 0.650 ± 0.009 (+0.113) | 0.681 ± 0.013 (+0.009) | 0.683 | tree max_depth 4, min_samples_leaf 2, n_components 10 |
| AdaBoost | 0.676 ± 0.012 (+0.006) | **0.682 ± 0.016** (+0.005) | 0.685 | estimator max_depth 4, n_estimators 226, learning_rate 0.177 |

AdaBoost has the best mean, but its lead is **smaller than the fold std**: against every other model the folds go both ways (corrected t-test p > 0.25). Tuning helps most where the defaults overfit (both forests +0.03; AdaBoost with stumps was already fine). The hyperparameters match how each method works: AdaBoost picks **shallow** trees (a weak learner) and many rounds; the forests limit their trees. Everything ends near 0.68: the limit is the information in ~10 features, not the model. I report **AdaBoost, 0.682 ± 0.016 (nested CV)**, tied with the other ensembles.

**Challenge 1, feature engineering** (nested CV with vs without the 3 new features): logistic regression +0.004 (p = 0.44), random forest −0.008 (p = 0.17), AdaBoost −0.005 (p = 0.41). A rate and an interaction help a linear model a little; trees already build them from `age` and `priors_count`. No gain beyond the fold std, so the features stay **off**.
**Challenge 2:** AdaBoost over logistic regression scores 0.657 vs 0.672: a weighted sum of linear models is still linear, so boosting has nothing to add.

### W7 · Selection metric and scoreboard

From week 7 the pipeline reports 8 metrics (accuracy, balanced accuracy, precision, recall, F1, F-beta 2, ROC-AUC, average precision) from **out-of-fold probabilities**, and optimises one: the selection metric.

**Selection metric: ROC-AUC.** COMPAS is a risk score used to *rank* defendants, and ROC-AUC measures exactly that ranking quality, without depending on the 0.5 threshold (a separate policy decision). It is also barely affected by `class_weight` and less noisy fold to fold than accuracy, so the corrected paired t-test can actually tell models apart with it. With mild class imbalance (45% reoffend), it isn't misleading; a recall-heavy F-beta would flag many more people and raise false positives, the most harmful error in this setting.

**Scoreboard** (`results/runs.csv`): stratified 5-fold CV on the development set, ROC-AUC. *Untuned* = `config.yaml` params (from W7 with `class_weight: balanced` where supported); *Tuned* = nested CV (30 trials, 5 inner folds) on the same outer folds; *Floor* = dummy.

| Model | Untuned ROC-AUC | Tuned (nested) ROC-AUC mean ± std | Floor | Chosen hyperparameters |
|---|---|---|---|---|
| **Gradient boosting** | 0.727 | **0.728 ± 0.015** | 0.500 | n_estimators 275, learning_rate 0.011, max_depth 4, min_samples_leaf 1, subsample 0.53 |
| HistGradientBoosting | 0.717 | 0.728 ± 0.015 | 0.500 | max_iter 82, learning_rate 0.111, max_leaf_nodes 4, min_samples_leaf 130, l2 0.0007 |
| Oblique random forest | 0.686 | 0.727 ± 0.015 | 0.500 | tree max_depth 13, min_samples_leaf 91, n_components 8 |
| AdaBoost | 0.723 | 0.726 ± 0.014 | 0.500 | estimator max_depth 4, n_estimators 55, learning_rate 0.167 |
| Random forest | 0.684 | 0.726 ± 0.013 | 0.500 | max_depth 8, min_samples_leaf 46, max_features 0.5 |
| Logistic regression | 0.719 | 0.718 ± 0.014 | 0.500 | C 0.0022 |
| Decision tree | 0.606 | 0.718 ± 0.015 | 0.500 | max_depth 9, min_samples_leaf 100, gini |
| Naive Bayes | 0.685 | 0.715 ± 0.011 | 0.500 | var_smoothing 0.90 |
| Dummy (floor) | 0.500 | — | 0.500 | — |

**Best vs the others (corrected paired t-test, ROC-AUC):** gradient boosting is **not** significantly better than HistGradientBoosting (p = 0.55), oblique RF (p = 0.42), AdaBoost (p = 0.25) or random forest (p = 0.34). It **is** better than logistic regression (+0.010, 5/5 folds, p = 0.005), the tuned tree (p = 0.04) and Naive Bayes (p = 0.008). On ROC-AUC, unlike accuracy, the ensembles separate from the single models, because ROC-AUC uses the whole ranking and is less noisy.

Other findings ([notebook](notebooks/week07_boosting_and_metrics.ipynb)):
- At the 0.5 threshold, gradient boosting has precision 0.68 but recall 0.55. A threshold of 0.4 raises recall to 0.69 for 6 points of precision, while ROC-AUC stays at 0.725.
- `class_weight="balanced"` raises recall (HGB 0.56 → 0.63) with ROC-AUC unchanged, but raises the false positive rate in every race group (African-American 0.31 → 0.38, Caucasian 0.19 → 0.24). The gap between the groups remains.
- **Part B, feature selection:** `VoteSelector(min_votes=2)` keeps only `age` and `priors_count`. ROC-AUC goes from 0.727 to 0.723 (p = 0.41): a 2-feature model scores the same as the 10-feature one.

## Best model (current)

**Tuned gradient boosting: ROC-AUC 0.728 ± 0.015 (nested CV, development set)**, with a small learning rate (0.011), 275 shallow trees (depth 4) and `subsample` ≈ 0.5. It's tied with the other ensembles (HistGradientBoosting is an equally good and much faster alternative) and significantly better than logistic regression, the single tree and Naive Bayes. Across all weeks the conclusion is the same: once overfitting is controlled, every reasonable model reaches about the same score on these ~10 features (accuracy ≈ 0.68, ROC-AUC ≈ 0.73). The choices that matter more are the **threshold** and the **fairness** trade-off: every model so far flags African-American defendants who did not reoffend more often than Caucasian ones. The locked test set will be used once, for the final model.

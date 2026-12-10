# Exploratory Topics in AI · ML pipeline (COMPAS two-year recidivism, + Adult income)

Individual repository for the practical classes of *Exploratory Topics in Artificial Intelligence* (NOVA IMS): a configurable ML pipeline, run from the terminal, built up week by week.

## Overview

The pipeline predicts **`two_year_recid`**: will a defendant be rearrested within two years? The data is the COMPAS dataset published by ProPublica in 2016. COMPAS is a commercial risk score (1–10) used by courts in Broward County, Florida, and ProPublica found that Black defendants who did **not** reoffend were flagged as high risk about twice as often as white defendants who didn't.

So the project has two questions:
1. **How well can we predict reoffending** from the case facts (age, sex, prior and juvenile offences, charge degree)?
2. **Is the model equally wrong for everyone?** `race` is never a feature: it's kept aside only to audit the false positive rate by group. COMPAS's own score (`decile_score`, `score_text`) is kept only for comparison.

Since week 9 the same code also runs a second problem, the **Adult income** data (does a person earn more than 50K a year?), from its own config file: see [Beyond COMPAS](#beyond-compas-w9-option-a-adult-income).

## Repository structure

```
config.yaml            every decision for COMPAS: data, cleaning rules, preprocessing, anomaly score, feature selection, CV + metrics, model, tuning, output
config_adult.yaml      the same for the Adult income data (week 9)
main.py                one run = clean → split → CV (+ nested CV tuning) → reports → scoreboard row → saved model
predict.py             predicts a new CSV with the saved model, one row out per row in (week 10)
compare.py             corrected paired t-test between two runs of a scoreboard
src/
  data.py              load_config(), load_data()
  preprocessing.py     cleaning rules, missingness flags, engineered features, dev/test split, numeric imputers,
                       ColumnTransformer, AnomalyScore (week 11)
  model.py             model registry (_MODELS, incl. xgboost), build_pipeline(), VoteSelector, features_used()
  evaluate.py          scorers, CV with out-of-fold probabilities, reports, fairness, corrected paired t-test
  tuning.py            Optuna tuning, nested CV, tuning report
  results.py           save_scores() (the scoreboard), save_run() (a full text report per run)
  explain.py           permutation importance, SHAP and LIME of the final model; explain_global(), explain_rows() (week 13)
data/                  compas_two_year_recidivism.csv, compas_new_people.csv; adult_train.csv, adult_new.csv (+ ADULT_README.md)
results/               runs.csv (the COMPAS scoreboard) + one full report per run; results/adult/ the same for Adult;
                       explain_<run>/: the explanation plots of a run (week 13)
predictions/           adult_new_predictions.csv: the 2,000 new Adult people, predicted (week 9)
models/                the saved fitted pipelines (not committed: rebuilt by every run of main.py)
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
| W8 | [week08_xgboost_and_feature_selection.ipynb](notebooks/week08_xgboost_and_feature_selection.ipynb): XGBoost and its brakes, the votes, the leakage trap, selection on/off |
| W9 | [week09_beyond_compas.ipynb](notebooks/week09_beyond_compas.ipynb): Adult income: cleaning check, runs vs the target scores, features kept, predictions |
| W10 | [week10_missing_values_and_deployment.ipynb](notebooks/week10_missing_values_and_deployment.ipynb): the label trap, which imputer guesses best, imputers in the pipeline, predicting new people |
| W11 | [week11_outliers.ipynb](notebooks/week11_outliers.ipynb): Isolation Forest vs LOF, are the outliers the reoffenders, the anomaly score as a feature |
| W13 | [week13_explanations.ipynb](notebooks/week13_explanations.ipynb): permutation importance vs SHAP, two people explained with SHAP and LIME, LIME stability, fairness by race (proxies) |

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python main.py                                  # COMPAS: the model in config.yaml (XGBoost), tuned
python main.py --no-tuning                      # quick check: default hyperparameters only
python main.py --model random_forest            # any model; its params come from model.presets
python main.py --model adaboost --trials 5      # fewer Optuna trials while testing
python main.py --imputer knn --anomaly lof --selection on    # override one setting without editing the config
python main.py --clip on                        # clip numeric columns to learned 1st/99th percentiles (W11 challenge)
python main.py config_adult.yaml                # another problem: its own config (week 9)
python main.py --no-tuning --explain off        # skip the explanations (week 13) for a quick run

python predict.py data/compas_new_people.csv predictions.csv                                    # predict new people
python predict.py data/adult_new.csv predictions/adult_new_predictions.csv --config config_adult.yaml
python compare.py <run_a> <run_b>               # corrected paired t-test of two runs (--scoreboard results/adult/runs.csv)
```

Every run prints all metrics and the features that reach the model, explains the final model (if `explain.enabled`: plots in `results/explain_<run>/`), adds one row to the config's scoreboard (`results/runs.csv`, or `results/adult/runs.csv`), writes a full report (per-fold tables, tuning, confusion matrix, fairness) to `results/<run>_<model>.txt` and saves the final fitted pipeline to `output.model_path` (`models/model.joblib`), which `predict.py` loads. The locked test set is never used.

On macOS, XGBoost needs the OpenMP runtime: `brew install libomp` if `import xgboost` fails.

## Pipeline progress

| Week | What changed in the pipeline, and why |
|---|---|
| **W2** | Baseline: `main.py` + `config.yaml` + `src/` (data, preprocessing, model, evaluate, results). Missing values dropped, categories one-hot encoded as they are, logistic regression on one train/test split, false positive rate by race vs COMPAS. First change: a decision tree as an alternative model. |
| **W3** | EDA → cleaning rules in `config.yaml → diagnostics`: placeholder tokens (`-`, `?`, …) and domain-rule violations become NaN, spellings canonicalised, 72 duplicates and 3 redundant columns dropped. Preprocessing as a leak-safe `ColumnTransformer`: imputation matched to the missingness mechanism (+ `_was_missing` flags for the MNAR columns), target encoding, robust scaling. Every row can now be predicted. |
| **W4** | Honest evaluation: a **locked test set** (20%, stratified, seed 42) and **stratified 5-fold CV of the whole pipeline** on the development set; dummy and random forest models; train–validation gap reported. Challenge: `imputation.numeric_strategy: "knn"` option (scale, then KNN-impute). |
| **W5** | **Hyperparameter tuning** with Optuna (seeded TPE, 30 trials, 5 inner folds) and **nested CV** for the honest score; search spaces in `config.yaml` for the decision tree, logistic regression (`C`) and random forest; tuning report with the optimism check. |
| **W6** | **Ensembles:** `oblique_random_forest()` and `adaboost()` in `_MODELS`, with search spaces. Challenge: `add_engineered_features()` (`priors_per_adult_year`, `has_juvenile_record`, `young_repeat_offender`), switched on with `feature_engineering.enabled` (off: no significant gain). |
| **W7** | **Boosting + evaluation with probabilities:** `gradient_boosting`, `hist_gradient_boosting`, `naive_bayes` models with search spaces; **8 metrics** (`cv.metrics`) and **one selection metric** (`cv.selection_metric: roc_auc`) for tuning and ranking; CV returns **out-of-fold probabilities** (confusion matrix and fairness report computed from them); no-model floor on the same folds; the **scoreboard** `results/runs.csv`; corrected paired t-test. Part B: optional `VoteSelector` feature-selection step (`feature_selection` in `config.yaml`). Command-line overrides `--model`, `--no-tuning`, `--trials`. |
| **W8** | **XGBoost** (`"xgboost"` in `_MODELS`, preset with gentler defaults, search space with its own brakes `gamma`, `reg_alpha`, `reg_lambda`, `min_child_weight`) is now `model.type`. **Feature selection done right:** `VoteSelector` (L1 voter on `liblinear`) is a step of the Pipeline, so it is re-fitted in every fold; `build_pipeline()` takes a cache folder (`memory=`, a new `tempfile.mkdtemp()` per run, deleted at the end) so tuning doesn't refit prep/selection in every trial; `select__min_votes` is tuned with the model; the run prints the features kept; selection is recorded on the scoreboard and in the report header. A3: tuned XGBoost with and without selection, `compare.py` for the corrected test. |
| **W9** | **Beyond COMPAS (option A, Adult income):** `main.py` takes the config file as an argument (`python main.py config_adult.yaml`); every COMPAS assumption moved out of `src/` into the config: placeholders cleaned in **every** text column (not only the mapped ones), the audited score (`data.reference_score`) optional instead of a hard-coded `score_text`, the fairness report generic (FPR, TPR and share predicted 1 per group), a run stops if a listed feature is missing and lists the columns left out. Own `output` folder per config. Predictions for `adult_new.csv` in `predictions/`. |
| **W10** | **Missing values + deployment:** `_NUMERIC_IMPUTERS` (`median`, `mean`, `knn`, `iterative` = MICE, `random_forest` = missForest), numeric columns **scaled first, then imputed**; imputer in the report header and on the scoreboard. `main.py` **saves the final fitted pipeline** (`output.model_path`, joblib); new **`predict.py`** cleans a new CSV with the same rules (never dropping a row), checks the columns, predicts every row. `compas_new_people.csv` in `data/`; `models/` and `predictions.csv` in `.gitignore`. |
| **W11** | **Outliers:** `AnomalyScore` step (Isolation Forest or LOF with `novelty=True`, fitted on each fold's training rows) right after `"prep"`, appending `anomaly_score` as a feature; `anomaly` section in the config (`method: none` by default), `--anomaly` override, anomaly method on the scoreboard and in the report; `features_used()` passes the names through the step. `predict.py` unchanged: the fitted detector is part of the saved pipeline. Challenge "cap instead of score": `QuantileClipper` (learns each numeric column's 1st/99th percentile on the training rows, clips to them; first step of the numeric branch), `preprocessing.clipping` in both configs (off by default), `--clip on/off`, clipping on the scoreboard and in the report header. |
| **W13** | **Explaining the model:** new `src/explain.py` (the course's nine functions: `permutation_importances` on the validation rows of each fold, `shap_explanation` with TreeSHAP or the model-agnostic fallback, `lime_explanations` on the whole pipeline, and the plots), `explain` section in `config.yaml` (`ids: [9783, 2656]`; in `config_adult.yaml` off), called by `main.py` after the final refit: global rankings + two people explained, printed, added to the report, plots saved to `results/explain_<run>/`; `--explain on/off` override; `shap`, `lime` in `requirements.txt`. The model itself is unchanged (run `20261210_122945` = last week's best run, same score). |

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

### W8 · XGBoost and feature selection

**XGBoost, untuned** (same folds, ROC-AUC): library defaults (depth 6, learning rate 0.3) 0.706 ± 0.024, with the largest train–validation gap (+0.083); the preset (300 trees, learning rate 0.05, depth 4) 0.724 ± 0.017, significantly better than the defaults (5/5 folds, p = 0.04) and tied with gradient boosting (0.727, p = 0.30). On fold 1, every new brake closes the gap: `gamma` = 1 cuts the trees from 10,475 to 695 leaves and raises validation ROC-AUC from 0.666 to 0.725 ([notebook](notebooks/week08_xgboost_and_feature_selection.ipynb)).

**A3, does selection pay off?** XGBoost tuned (30 trials, nested CV 5 × 5), with and without the `VoteSelector` (`select__min_votes` tuned with the model):

| Run | Feature selection | Features kept (final model) | ROC-AUC (nested) mean ± std | Accuracy | F1 |
|---|---|---|---|---|---|
| `20261124_204616` | off | 10 (all) | **0.729 ± 0.014** | 0.682 | 0.618 |
| `20261124_204551` | on (`min_votes` tuned) | **2**: `age`, `priors_count` | 0.725 ± 0.012 | 0.680 | 0.612 |

Corrected paired t-test (`python compare.py 20261124_204551 20261124_204616`): with − without = −0.004, 2/5 folds, p = 0.32: **no significant difference**. The `min_votes` chosen by nested CV changes from fold to fold (1, 3, 2, 3, 2), but with only 10 features it hardly matters: only `age` and `priors_count` get any vote (3 of 3 each), every other feature gets 0, so `min_votes` 1, 2 and 3 keep the same 2 columns. Tuned XGBoost (0.729) ties with last week's tuned gradient boosting (0.728, p = 0.87).

The smaller model is **as good**: two features carry almost all the ranking information on COMPAS, which confirms week 7's Part B. I still keep selection **off** for COMPAS: it costs ~3 extra model fits per fold, buys no score, and the mean is (not significantly) lower; and the two MNAR flags and `c_charge_degree` are cheap, interpretable features worth keeping. Selection pays off where there are many useless columns: on Adult (W9) it removes 28 of 36 columns with no loss.

### W10 · Missing values and predicting new data

**The label trap:** filling each gap with the mean of the people with the same label, on all rows, raises CV ROC-AUC from 0.724 to 0.790. That's leakage (the filled value *is* the label), and it can't run on a new person, who has no label. Our imputers learn from the features only.

**Which imputer guesses best?** 200 known values of `age` and `priors_count` hidden in fold 1 (mean absolute error):

| Columns the imputer sees | Column | median | mean | knn | iterative (MICE) | random_forest |
|---|---|---|---|---|---|---|
| the 5 numeric features | `age` (years) | 9.16 | 9.26 | 10.87 | 8.96 | 8.97 |
| | `priors_count` | 3.08 | 3.47 | 3.74 | 3.26 | 3.06 |
| + `age_cat` as 0/1/2 | `age` (years) | 9.16 | 9.26 | 4.34 | 4.50 | **4.03** |
| | `priors_count` | 3.08 | 3.47 | 3.98 | 3.16 | 3.10 |

**A1, the imputers in the pipeline** (XGBoost preset, tuning off, same folds; `python main.py --no-tuning --imputer <name>`):

| Imputer | ROC-AUC mean ± std | Accuracy | vs median (corrected t-test) |
|---|---|---|---|
| **median** | 0.724 ± 0.017 | 0.680 | — |
| knn | 0.725 ± 0.015 | 0.677 | +0.001, 3/5 folds, p = 0.66 |
| iterative | 0.724 ± 0.018 | 0.675 | −0.000, 2/5, p = 0.93 |
| random_forest | 0.723 ± 0.016 | 0.676 | −0.001, 1/5, p = 0.39 |

**I keep the median.** No imputer is significantly different: only ~3–7% of each column is missing, the two informative gaps already have their `_was_missing` flags, and the model-based imputers only see the five numeric columns, which say little about each other (they help only when they can see `age_cat`). The median is the simplest, fastest, and as good. (Scaling now comes *before* imputation; with the median this changes nothing for tree models and moves logistic regression by < 0.001, because the robust scaler's IQR is now learned on the observed values only.)

**Predicting new data.** `main.py` saves the final fitted pipeline (every learned value: medians, encodings, scaling, the model) to `models/model.joblib`. Then:

```bash
python predict.py data/compas_new_people.csv predictions.csv
```

writes `predictions.csv` with one row per input row (20 in, 20 out): `id`, `probability` (of reoffending within two years) and `prediction` (1 if probability ≥ 0.5; `--threshold` changes it). The new file is cleaned with the same rules but no row is ever dropped: `priors_count = "?"` and a missing age are filled by the saved imputer, the unseen charge degree `"X"` is handled by the encoder, and the same person twice gets the same prediction twice. `predict.py` stops with a clear message if a column the model needs is missing.

### W11 · Outliers and the anomaly score

**My guess, before running anything:** the anomaly score will **not** improve the model. XGBoost already splits on `age`, `priors_count` and the juvenile counts, which are exactly what makes someone unusual here, so a score built from the same columns adds little new information. I expected the most unusual people to reoffend **more** than average (long records), but not to be a group the model misses.

**Are the people who reoffend the outliers?** Partly ([notebook](notebooks/week11_outliers.ipynb)):

| Detector | Top 5% most unusual | Reoffend, top 5% | Reoffend, the rest | Mean priors, top 5% |
|---|---|---|---|---|
| Isolation Forest | 290 people | **0.58** | 0.44 | 8.8 |
| LOF (k = 20) | 289 people | 0.52 | 0.45 | 2.6 |

The Isolation Forest outliers (many juvenile records combined with many priors) do reoffend more; LOF's (people in a sparse spot next to tight groups of identical young people) much less so. The two detectors don't agree (no person in both top 10s, rank correlation 0.34). LOF needs `n_neighbors` larger than the largest group of identical rows (14 here), so k = 20.

**Does the score help?** (XGBoost preset, tuning off, same folds; `python main.py --no-tuning --anomaly <method>`)

| Anomaly score | ROC-AUC mean ± std | Accuracy | vs none (corrected t-test) |
|---|---|---|---|
| **none** | 0.724 ± 0.017 | 0.680 | — |
| isolation_forest | 0.719 ± 0.016 | 0.673 | −0.005, 2/5 folds, p = 0.32 |
| lof | 0.721 ± 0.016 | 0.673 | −0.003, 0/5 folds, p = 0.13 |

**My guess was right:** neither score helps; both are slightly (not significantly) worse. The score is a function of features the model already has, so the trees can already isolate those people themselves; what it adds is one more noisy column (fitted on the training rows, so slightly different on new rows). Outliers here are not errors (the 6 people with 30+ priors are adults aged 39–61 with long records), so they stay in the data. `anomaly.method` stays `none`.

**Challenge, cap instead of score.** `QuantileClipper` (in `src/preprocessing.py`) learns the 1st and 99th percentile of each numeric column on the training rows of each fold and clips every row to them; it is the first step of the numeric branch (clip → scale → impute), so new people are clipped to the saved limits and NaN stays NaN for the imputer. On COMPAS it caps `age` to 20–67, the juvenile counts to 2 and `priors_count` to 23 (about 1–2% of the values per column); on Adult, e.g., `capital_gain` to 15,024 and `hours_per_week` to 8–80. Tuning off, same folds, each run vs the same run without clipping (`python main.py [config_adult.yaml] --no-tuning --model <m> --clip on`):

| Data | Model | Without clipping | With clipping | Difference (corrected t-test) |
|---|---|---|---|---|
| COMPAS | XGBoost (preset) | 0.724 (`204519`) | 0.721 (`210210`) | −0.003, 1/5 folds, p = 0.21 |
| COMPAS | logistic regression | 0.719 (`210213`) | 0.719 (`210215`) | +0.000, 4/5, p = 0.29 |
| Adult | XGBoost (preset, selection on) | 0.913 (`204446`) | 0.911 (`210218`) | **−0.002, 0/5, p = 0.03** |
| Adult | logistic regression (selection on) | 0.896 (`210225`) | 0.896 (`210231`) | +0.000, 4/5, p = 0.48 |

Clipping **never helps**, and on Adult it slightly but consistently hurts XGBoost. The extremes are real and informative: the 53 COMPAS people with 24+ priors reoffend 79% of the time (46% for everyone else), and the 50 Adult people with `capital_gain` above 15,024 earn > 50K 96% of the time. Clipping merges them with the people at the limit. Trees don't care about scale, so for them clipping can only remove information; logistic regression already gets the robust scaler, so the few clipped values barely move its coefficients. Like the anomaly score, the cap stays **off** (`clipping.enabled: false`); it is an option for a model sensitive to extreme values (e.g. KNN or an unscaled linear model).

### W13 · Explaining the model

Run `20261210_122945` (`python main.py`: tuned XGBoost, all 10 features, ROC-AUC 0.729 ± 0.014, same as last week). Plots: [`results/explain_20261210_122945/`](results/explain_20261210_122945/); details in the [notebook](notebooks/week13_explanations.ipynb).

**The 3 most important features**

| Rank | Permutation importance (drop in ROC-AUC, mean ± std over 5 folds) | mean \|SHAP\| (change in the probability, 1,000 rows) |
|---|---|---|
| 1 | `priors_count` 0.147 ± 0.012 | `priors_count` 0.136 |
| 2 | `age` 0.053 ± 0.008 | `age` 0.073 |
| 3 | `age_cat` 0.008 ± 0.004 | `age_cat` 0.029 |

![Permutation importance vs SHAP](results/explain_20261210_122945/rankings.png)

**Same order**, for the top 3 and down to `sex`, `juv_other_count` and `c_charge_degree` (below that, everything is ≈ 0 and the order is noise). The sizes differ for `age_cat`: 4× larger by SHAP. It is a coarse copy of `age`, so when it is shuffled the model still has `age` and the score barely drops (permutation importance sees it as redundant), while SHAP shares the credit for "young" between the two. The small features (`sex`, juvenile counts, charge degree) move the predictions a little (SHAP ≈ 0.01) without making the model more right (permutation ≈ 0.001–0.003). Directions in the beeswarm make sense: more priors → higher probability, older → lower.

**Two people in plain words**

![Person 9783: SHAP and LIME](results/explain_20261210_122945/person_9783.png)

- **Person 9783, probability 0.80** (23, male, 6 priors, felony charge; reoffended). *SHAP:* starting from the average person (0.47), his 6 priors add +0.20 and his young age adds +0.13 (`age` and `age_cat` +0.06 each); nothing else matters. *LIME:* "more than 4 priors" +0.36, "25 or younger" +0.16, "Less than 25" +0.06. **They agree** on the reasons, order and direction (LIME's weights are larger because it compares with fake people *without* more than 4 priors, not with the average person). LIME's fidelity is **R² 0.74** and its top 3 is the same across 10 seeds: **trustworthy**.
- **Person 2656, probability 0.20** (58, male, 1 prior, felony charge; did not reoffend). *SHAP:* his age lowers the probability by 0.17 (`age` −0.13, `age_cat` −0.03) and his single prior by 0.10. *LIME:* "0 < priors ≤ 2" −0.16, "older than 42" −0.14, plus "no other juvenile record" −0.06, which SHAP gives ≈ 0 (the average person has none either). **Same two reasons, same direction**, but LIME's fidelity is only **R² 0.26** (and its 3rd reason changes with the seed): its linear model fits the pipeline badly around him, so **not enough to trust LIME**; I rely on SHAP for him.

**Challenges** ([notebook](notebooks/week13_explanations.ipynb), sections 3–4):
- *LIME stability:* for 9783 the top 3 never changes with `num_features = 3` over 10 seeds; for 2656 the top 2 is always `priors_count`, `age`, but the 3rd changes (4 different sets out of 10), and more features don't raise R² (≈ 0.25 with 3, 5 or 8).
- *Fairness by race (out-of-fold, threshold 0.5):* FPR **0.30** for African-American vs **0.16** for Caucasian defendants, FNR 0.35 vs 0.58. Mean |SHAP| is about the same for every group, but **`priors_count` pushes the probability up for African-American defendants (+0.03 on average) and down for the others (−0.02 to −0.05)**, because the recorded priors differ (mean 4.3 vs 2.5). My guess was right: race is not a feature, but `priors_count` works as a proxy and reproduces the gap.

*Note:* with XGBoost 3.2, `shap.TreeExplainer` (shap 0.49, the last version for Python 3.10) can't read the model (`base_score` is stored as `'[4.5E-1]'`), so `shap_explanation()` uses its fallback. With 10 features that is SHAP's **exact** explainer (all 2¹⁰ feature subsets against the same 100 background rows): the same Shapley values, only slower (~20 s for all 5,771 rows; base + contributions = the probability, checked).

## Beyond COMPAS (W9, option A: Adult income)

The question: does a person earn more than 50,000 USD a year (`income_over_50k`, 24% yes)? 6,000 labelled people (`data/adult_train.csv`) and 2,000 new ones to predict (`data/adult_new.csv`); column descriptions in [`data/ADULT_README.md`](data/ADULT_README.md).

```bash
python main.py config_adult.yaml                     # XGBoost + feature selection, tuned (nested CV)
python main.py config_adult.yaml --no-tuning         # quick check
python predict.py data/adult_new.csv predictions/adult_new_predictions.csv --config config_adult.yaml
```

`python main.py` with no argument still runs COMPAS as before (the binary COMPAS run gives the same numbers as before this week, see W10 for the one deliberate change). The Adult runs have their own scoreboard and reports in `results/adult/` and their own saved model.

**Choices in `config_adult.yaml`** (from the course's data card): target `income_over_50k`; `id` and `fnlwgt` (a census sampling weight, not a property of the person) are not features; `education` is dropped as redundant with `education_num`. **Sensitive attribute: `sex`**, audited in the fairness report. `race` is also kept out of the features: a model deciding about income-related things shouldn't use either, and the remaining features still reach the target scores. (`relationship` = Husband/Wife still encodes sex in part, so the audit matters.) `?` becomes a missing value; the occupation gaps (which contain the workclass gaps) carry information (13% vs 25% earn > 50K), so they get an `occupation_was_missing` flag; `native_country` and `v01`–`v06` gaps are random and only imputed. Adult's own validity rules (age 17–100: COMPAS's `min: 18` would delete 74 valid 17-year-olds); `capital_gain = 99999` is the census top code, kept. Target encoding, because `native_country` has 41 values, many rare. The 25 undocumented `v01`–`v25` columns are features: feature selection decides.

**What broke, why, and how I fixed it**

| What broke | Why (the hidden COMPAS assumption) | Fix (general, both configs run) |
|---|---|---|
| `main.py` could only be pointed at another config with `--config` and printed "COMPAS" everywhere | one dataset | positional argument `python main.py config_adult.yaml` (default `config.yaml`; `--config` still works) |
| `KeyError: 'score_text'` in `split_features_target()` and `fairness_report()` | COMPAS's own score was hard-coded as an audit column | optional `data.reference_score` (`column`, `name`, `negative_values`) in the config; Adult sets it to `null` |
| `"?"` stayed a category in `workclass` (379), `occupation` (381), `native_country` (86) | `_canonicalize_categories()` only touches the columns listed in `canonical_categories` (COMPAS's `sex`, `race`, ...) | new `_replace_placeholders()`: the placeholder tokens are applied to **every** text column; check: 379 / 381 / 86 missing, no `"?"` left |
| fairness report talked about "people who did not reoffend" and only reported the FPR | binary COMPAS wording; with income, a positive prediction is the favourable outcome | generic report per group: FPR, TPR and share predicted 1 |
| a column missing from the feature lists would be silently left out | the ColumnTransformer drops unlisted columns without error | a run stops if a listed feature is missing from the data and prints the columns that are not used; the final line lists the features that reach the model (`features_used()`) |
| validity rules, duplicates, engineered features | `age >= 18`, `priors_count`, the week 6 formulas are COMPAS facts | all in the config: Adult's own `validity_rules`, `feature_engineering.enabled: false` (the formulas name COMPAS columns), `drop_duplicate_rows()` unchanged (no duplicates in Adult) |
| scoreboard and saved model would mix the two problems | one output folder | `output` per config: `results/adult/`, `models/adult_model.joblib` |

**Results** (`results/adult/runs.csv`; development set 4,800 rows, stratified 5-fold CV, nested 5 × 5 when tuned; targets ROC-AUC ≥ 0.90, accuracy ≥ 0.855, F1 ≥ 0.66):

| Run | Model | Tuned | Selection | Features | ROC-AUC | Accuracy | F1 | All 3 targets |
|---|---|---|---|---|---|---|---|---|
| `20261124_204438` | dummy (floor) | no | off | 36 | 0.500 | 0.761 | 0.000 | no |
| `20261124_204440` | decision tree (default) | no | off | 36 | 0.714 | 0.792 | 0.565 | no |
| `20261124_204443` | XGBoost (preset) | no | off | 36 | 0.905 | 0.859 | 0.666 | yes |
| `20261124_204446` | XGBoost (preset) | no | on | 8 | **0.913** | **0.864** | **0.686** | yes |
| `20261124_204633` | XGBoost | yes (nested) | off | 36 | 0.906 | 0.857 | 0.655 | no (F1) |
| `20261124_204705` | logistic regression | yes (nested) | on | 8 | 0.896 | 0.799 | 0.664 | no |
| **`20261124_204805`** | **XGBoost** | **yes (nested)** | **on** | **8** | **0.908 ± 0.014** | **0.858** | **0.666** | **yes** |

The final run (the `config_adult.yaml` default, whose model predicted the new people) reaches all three targets with nested CV. It is significantly better than tuned logistic regression (+0.012, 5/5 folds, p < 0.001); selection on vs off (tuned) +0.003, 4/5 folds, p = 0.25.

**Features kept:** `age`, `education_num`, `capital_gain`, `capital_loss`, `hours_per_week`, `marital_status`, `occupation`, `relationship`. **None of the `v01`–`v25` columns** gets a single vote from the three voters (neither does `native_country`, `workclass` or the missingness flag): they look like noise. Nested CV picks `min_votes` = 1 in 4 of 5 folds, and it keeps the same 8 features as 2. **Fairness by sex** (out-of-fold): FPR 0.02 for women vs 0.08 for men, TPR 0.55 vs 0.60, share predicted > 50K 0.08 vs 0.24 (base rates differ: 11% vs 30% of the development rows earn > 50K): the model under-predicts high income for women who have it more than for men.

**Predictions:** [`predictions/adult_new_predictions.csv`](predictions/adult_new_predictions.csv): 2,000 rows in, 2,000 rows out (`id`, `probability` of earning > 50K, `prediction` at 0.5); 19% predicted > 50K.

The hardest assumption to find was the cleaning one: nothing crashed, the `"?"` just silently became its own category, because the placeholder cleanup only ran on columns that had a spelling map in COMPAS; only the `value_counts` check showed it. The fairness report crashed loudly (`score_text`), so it was easy. What got me to the target scores was mostly the pipeline itself (target encoding of the many-valued categories, the missingness flag, XGBoost) plus **feature selection**: removing the 28 noise columns raised F1 from 0.655 to 0.666 (tuned) and from 0.666 to 0.686 (untuned) at the same ROC-AUC. Tuning didn't add anything on Adult: the untuned preset with selection (0.913) scores slightly higher than the tuned pipeline (0.908, p = 0.12); the preset was fixed before seeing these folds, so its CV score is honest too. F1 at the 0.5 threshold is the tightest target (recall only 0.60): a lower threshold would raise it, at the cost of accuracy.

## Best model (current)

**COMPAS: tuned XGBoost, ROC-AUC 0.729 ± 0.014 (nested CV, development set)**, accuracy 0.682, F1 0.618: 157 trees of depth 3, learning rate 0.04, `subsample` ≈ 0.5 and strong split pruning (`gamma` ≈ 2.7). It is the `config.yaml` default (median imputation, no anomaly score, no feature selection) and the model saved for `predict.py`. It ties with last week's tuned gradient boosting (0.728, p = 0.87) and the other ensembles, and is better than logistic regression, the single tree and Naive Bayes. Weeks 8–11 added options (selection, model-based imputers, anomaly scores) that **don't** change the score on COMPAS, each checked with the corrected test. Week 13 explains it: it relies on `priors_count` and age (`age`, `age_cat`) and little else, and `priors_count` carries the race gap in false positives.

**Adult income (W9): tuned XGBoost with feature selection, ROC-AUC 0.908 ± 0.014, accuracy 0.858, F1 0.666 (nested CV)**, on 8 of 36 columns.

On COMPAS, across all weeks the conclusion is the same: once overfitting is controlled, every reasonable model reaches about the same score on these ~10 features (accuracy ≈ 0.68, ROC-AUC ≈ 0.73). The choices that matter more are the **threshold** and the **fairness** trade-off: every model so far flags African-American defendants who did not reoffend more often than Caucasian ones. The locked test set will be used once, for the final model.

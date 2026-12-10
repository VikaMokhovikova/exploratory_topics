import argparse
import os
import shutil
import tempfile
from datetime import datetime

import joblib
import optuna
from sklearn.model_selection import StratifiedKFold

from src.data import load_config, load_data
from src.evaluate import (
    build_scorers, cross_validate_pipeline, cv_report, fairness_report, oof_classification_report,
)
from src.explain import explain_global, explain_rows
from src.model import build_pipeline, features_used
from src.preprocessing import (
    add_engineered_features, clean_dataset, drop_duplicate_rows, split_dev_test, split_features_target,
)
from src.results import save_run, save_scores
from src.tuning import nested_cross_validate, tune_pipeline, tuning_report


def parse_args():
    parser = argparse.ArgumentParser(description="Configurable ML pipeline: one run = one row on the scoreboard.")
    parser.add_argument("config_file", nargs="?", help="config file (default: config.yaml, the COMPAS pipeline)")
    parser.add_argument("--config", help="same as the positional argument (kept for older commands)")
    parser.add_argument("--model", help="override model.type; params come from model.presets[<model>]")
    parser.add_argument("--no-tuning", action="store_true", help="override tuning.enabled to false")
    parser.add_argument("--trials", type=int, help="override tuning.n_trials (e.g. 5 while testing)")
    parser.add_argument("--imputer", help="override preprocessing.imputation.numeric_strategy "
                                          "(median | mean | knn | iterative | random_forest)")
    parser.add_argument("--anomaly", help="override anomaly.method (none | isolation_forest | lof)")
    parser.add_argument("--selection", choices=["on", "off"], help="override feature_selection.enabled")
    parser.add_argument("--clip", choices=["on", "off"], help="override preprocessing.clipping.enabled")
    parser.add_argument("--explain", choices=["on", "off"], help="override explain.enabled (week 13)")
    return parser.parse_args()


def apply_overrides(config: dict, args) -> dict:
    """Command-line overrides, so every experiment can be run without editing the config file."""
    if args.model:
        presets = config["model"].get("presets", {})
        config["model"]["type"] = args.model
        config["model"]["params"] = presets.get(args.model, {})
    if args.no_tuning:
        config.setdefault("tuning", {})["enabled"] = False
    if args.trials:
        config.setdefault("tuning", {})["n_trials"] = args.trials
    if args.imputer:
        config["preprocessing"].setdefault("imputation", {})["numeric_strategy"] = args.imputer
    if args.anomaly:
        config.setdefault("anomaly", {})["method"] = args.anomaly
    if args.clip:
        config["preprocessing"].setdefault("clipping", {})["enabled"] = args.clip == "on"
    if args.selection:
        config.setdefault("feature_selection", {})["enabled"] = args.selection == "on"
    if args.explain:
        config.setdefault("explain", {})["enabled"] = args.explain == "on"
    return config


def main():
    args = parse_args()
    config_path = args.config_file or args.config or "config.yaml"
    config = apply_overrides(load_config(config_path), args)
    config["_config_path"] = config_path
    run = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_type = config["model"]["type"]
    output = config.get("output", {})

    df_raw = load_data(config["data"]["path"])
    df_clean = clean_dataset(df_raw, config["diagnostics"])
    df_clean = drop_duplicate_rows(df_clean, config["diagnostics"].get("id_column"))

    feature_engineering = config.get("feature_engineering", {})
    if feature_engineering.get("enabled", False):
        df_clean = add_engineered_features(df_clean)
        config["preprocessing"]["numeric_features"] = (config["preprocessing"]["numeric_features"]
                                                       + feature_engineering["new_numeric_features"])

    mnar_sources = config["preprocessing"].get("mnar_indicator_sources", [])
    X, y, extras = split_features_target(df_clean, config["data"], mnar_sources)

    # A column not listed as a feature is silently left out by the ColumnTransformer: say so.
    listed = set(config["preprocessing"]["numeric_features"] + config["preprocessing"]["categorical_features"]
                 + [f"{c}_was_missing" for c in mnar_sources])
    missing_features = sorted(listed - set(X.columns))
    if missing_features:
        raise ValueError(f"Features listed in {config_path} but not in the data: {missing_features}")
    unused = [c for c in X.columns if c not in listed]

    # From here on, every decision uses the development set only; the test set stays locked.
    X_dev, X_test, y_dev, y_test, extras_dev, extras_test = split_dev_test(
        X, y, extras,
        test_size=config["test_set"]["size"],
        random_state=config["test_set"]["random_state"],
    )
    cv_config = config["cv"]
    shuffle = cv_config.get("shuffle", True)
    cv = StratifiedKFold(n_splits=cv_config["n_splits"], shuffle=shuffle,
                         random_state=cv_config.get("random_state") if shuffle else None)
    metrics = cv_config["metrics"]
    selection_metric = cv_config["selection_metric"]
    scorers = build_scorers(metrics)
    n_jobs = cv_config.get("n_jobs", 1)
    imputer = config["preprocessing"].get("imputation", {}).get("numeric_strategy", "median")
    anomaly_config = config.get("anomaly") or {"method": "none"}
    feature_selection = config.get("feature_selection", {})
    clipping = bool((config["preprocessing"].get("clipping") or {}).get("enabled", False))
    print(f"Config: {config_path}   |   data: {config['data']['path']}   |   target: {config['data']['target']}")
    print(f"Model: {model_type}   |   selection metric: {selection_metric}   |   "
          f"{cv_config['n_splits']}-fold CV   |   imputer: {imputer}   |   clipping: {'on' if clipping else 'off'}   |   anomaly: {anomaly_config.get('method')}   |   "
          f"feature selection: {'on' if feature_selection.get('enabled') else 'off'}")
    print(f"Data:  {len(X_dev)} development rows   |   {len(X_test)} test rows locked away (not used)")
    if unused:
        print(f"Columns in the data but not used as features: {unused}")

    # Cache folder for the fitted prep / anomaly / selection steps (week 8): reused across
    # tuning trials on the same rows. A new folder per run, deleted at the end.
    cache_dir = tempfile.mkdtemp(prefix="pipeline_cache_")
    try:
        pipeline = build_pipeline(config["preprocessing"], config["model"], feature_selection,
                                  memory=cache_dir, anomaly_config=anomaly_config)
        floor_pipeline = build_pipeline(config["preprocessing"], {"type": "dummy"})
        floor_scores, _ = cross_validate_pipeline(floor_pipeline, X_dev, y_dev, cv,
                                                  {selection_metric: scorers[selection_metric]}, selection_metric, n_jobs)
        fold_scores, oof_proba = cross_validate_pipeline(pipeline, X_dev, y_dev, cv, scorers, selection_metric, n_jobs)
        floor, untuned = floor_scores["validation"].mean(), fold_scores["validation"].mean()

        print(f"\nDefault hyperparameters ({config_path})")
        print(f"  {selection_metric}: {untuned:.3f} ± {fold_scores['validation'].std(ddof=1):.3f}   "
              f"train-validation gap: {fold_scores['gap'].mean():+.3f}   no-model floor: {floor:.3f}")
        report = (f"Hyperparameters from {config_path}: {config['model'].get('params')}\n\n"
                  + cv_report(fold_scores, metrics, selection_metric, "Cross-validation")
                  + f"\n\nNo-model floor (dummy, same folds): {selection_metric} = {floor:.3f}")
        final_scores = fold_scores

        tuning_config = config.get("tuning", {})
        tuning_enabled = tuning_config.get("enabled", False)
        if tuning_enabled:
            search_spaces = tuning_config.get("search_spaces") or {}
            if model_type not in search_spaces:
                raise ValueError(f"tuning is enabled but {config_path} has no tuning.search_spaces for "
                                 f"'{model_type}'. Add one, or set tuning.enabled: false.")
            search_space = dict(search_spaces[model_type])
            if feature_selection.get("enabled", False) and feature_selection.get("search_space"):
                search_space.update(feature_selection["search_space"])
            if anomaly_config.get("method", "none") != "none" and anomaly_config.get("search_space"):
                search_space.update(anomaly_config["search_space"])
            n_trials = tuning_config["n_trials"]
            tuning_seed = tuning_config["random_state"]
            optuna.logging.set_verbosity(optuna.logging.WARNING)
            inner_cv = StratifiedKFold(n_splits=tuning_config["n_splits"], shuffle=True, random_state=tuning_seed)

            # Honest estimate on the same outer folds; its out-of-fold probabilities feed the reports.
            print(f"\nTuning ({n_trials} trials, nested CV) ... this takes a while", flush=True)
            final_scores, oof_proba = nested_cross_validate(
                pipeline, X_dev, y_dev, cv, inner_cv, scorers, selection_metric,
                search_space, n_trials, tuning_seed, n_jobs=n_jobs,
            )
            print(f"  {selection_metric}: {final_scores['validation'].mean():.3f} ± "
                  f"{final_scores['validation'].std(ddof=1):.3f}   (honest estimate of the tuned model)")
            report += "\n\n" + cv_report(final_scores, metrics, selection_metric,
                                         "Nested cross-validation (the tuning procedure, estimated honestly)")

            # The hyperparameters that are kept: the same procedure, once, on all development rows.
            pipeline, study = tune_pipeline(pipeline, X_dev, y_dev, inner_cv, scorers[selection_metric],
                                            search_space, n_trials, tuning_seed, n_jobs=n_jobs)
            print("  Chosen hyperparameters:")
            for name, value in study.best_params.items():
                print(f"    {name.replace('model__', ''):<20s} {value:.4g}" if isinstance(value, float)
                      else f"    {name.replace('model__', ''):<20s} {value}")
            report += "\n\n" + tuning_report(study, final_scores, selection_metric)

        print(f"\nAll metrics ({'tuned model' if tuning_enabled else 'default hyperparameters'}, mean ± std)")
        for name in metrics:
            print(f"  {name:<18s} {final_scores[name].mean():.3f} ± {final_scores[name].std(ddof=1):.3f}")
        report += "\n\n" + oof_classification_report(y_dev, oof_proba)
        report += "\n" + fairness_report(y_dev, oof_proba, extras_dev, sensitive_attr=config["data"]["sensitive_attr"],
                                         reference=config["data"].get("reference_score"))

        pipeline.fit(X_dev, y_dev)
        kept = features_used(pipeline)
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)

    refit = f"Final model: {model_type} refit on all {len(X_dev)} development rows."
    kept_line = f"Features kept ({len(kept)}): {', '.join(kept)}"
    report += "\n" + refit + "\n" + kept_line + "\n"

    # The final fitted pipeline: what predict.py loads to predict new data (week 10).
    model_path = output.get("model_path", "models/model.joblib")
    os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
    pipeline.set_params(memory=None)                # the cache folder is deleted; the saved model doesn't need it
    joblib.dump(pipeline, model_path)

    row = {"run": run, "config": config_path, "data": config["data"]["path"], "model": model_type,
           "tuned": tuning_enabled,
           "feature_selection": bool(feature_selection.get("enabled", False)),
           "feature_engineering": bool(feature_engineering.get("enabled", False)),
           "imputer": imputer, "clipping": clipping, "anomaly": anomaly_config.get("method", "none"),
           "encoder": config["preprocessing"]["encoder"], "scaler": config["preprocessing"]["scaler"],
           "params": str(config["model"].get("params")), "tuned_params": str(study.best_params) if tuning_enabled else "",
           "n_features": len(kept),
           "metric": selection_metric, "mean": final_scores["validation"].mean(),
           "std": final_scores["validation"].std(ddof=1), "untuned": untuned, "floor": floor,
           **{f"fold_{i}": score for i, score in enumerate(final_scores["validation"], start=1)},
           **{f"cv_{name}": final_scores[name].mean() for name in metrics}}
    runs = save_scores(output.get("scoreboard", "results/runs.csv"), row)
    same = runs[(runs["data"] == row["data"]) & (runs["metric"] == selection_metric)]
    columns = [c for c in ["run", "model", "tuned", "feature_selection", "imputer", "clipping", "anomaly",
                           "mean", "std", "untuned", "floor"] if c in same.columns]
    board = (same.sort_values("mean", ascending=False)[columns]
             .rename(columns={"mean": selection_metric, "feature_selection": "select"})
             .to_string(index=False, na_rep="", float_format=lambda v: f"{v:.3f}"))
    print(f"\nScoreboard (runs on the same data and metric; best first)\n{board}")
    report += f"\nScoreboard:\n{board}\n"

    # Week 13: explain the final model (global rankings + chosen people), plots in results/explain_<run>/.
    explain_config = config.get("explain") or {}
    if explain_config.get("enabled", False):
        print("\nExplaining the final model (permutation importance refits the pipeline once per fold) ...", flush=True)
        explain_dir = os.path.join(output.get("results_dir", "results"), f"explain_{run}")
        explanations = explain_global(pipeline, X_dev, y_dev, cv, config, explain_dir)
        id_column = config["diagnostics"].get("id_column")
        if id_column and explain_config.get("ids"):
            ids = df_clean[id_column].loc[X_dev.index]
            rows = X_dev[ids.isin(explain_config["ids"]).to_numpy()]
            rows.index = ids[rows.index]
            explanations += explain_rows(pipeline, X_dev, rows, config, explain_dir)
        print(explanations)
        report += explanations

    path = save_run(output.get("results_dir", "results"), run, config, report)
    print(f"\n{refit}\n{kept_line}\nModel saved: {model_path}   (python predict.py <new.csv> --config {config_path})"
          f"\nFull report (per-fold tables, tuning, confusion matrix, fairness): {path}")


if __name__ == "__main__":
    main()

"""
Predicts a CSV of new people with the pipeline saved by main.py: no training, no tuning.

    python predict.py data/compas_new_people.csv predictions.csv
    python predict.py data/adult_new.csv predictions/adult_new_predictions.csv --config config_adult.yaml
"""
import argparse

import joblib
import pandas as pd

from src.data import load_config
from src.preprocessing import clean_dataset, split_features_target


def predict(df: pd.DataFrame, pipeline, config: dict, threshold: float = 0.5) -> pd.DataFrame:
    """
    Returns the id, the probability of the positive class and the prediction (at `threshold`)
    for every row of `df`. The rows are cleaned with the same rules as the training data, but
    never dropped (no `drop_duplicate_rows`): every row gets an answer.
    """
    clean = clean_dataset(df, config["diagnostics"])
    X, _, _ = split_features_target(clean, config["data"], config["preprocessing"].get("mnar_indicator_sources", []))
    needed = list(getattr(pipeline, "feature_names_in_", []))
    missing = [c for c in needed if c not in X.columns]
    if missing:
        raise ValueError(f"The input lacks columns the model needs: {missing}")
    probability = pipeline.predict_proba(X[needed] if needed else X)[:, 1]
    predictions = pd.DataFrame({"id": df[config["diagnostics"]["id_column"]].values,
                                "probability": probability,
                                "prediction": (probability >= threshold).astype(int)})
    assert len(predictions) == len(df), "every input row must get exactly one prediction"
    return predictions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict a CSV with the model saved by main.py.")
    parser.add_argument("input", help="CSV with the same columns as the training data (no target needed)")
    parser.add_argument("output", nargs="?", default="predictions.csv", help="where to write the predictions")
    parser.add_argument("--config", default="config.yaml", help="the config the model was trained with")
    parser.add_argument("--threshold", type=float, default=0.5, help="probability from which the prediction is 1")
    args = parser.parse_args()

    config = load_config(args.config)
    pipeline = joblib.load(config["output"]["model_path"])
    predictions = predict(pd.read_csv(args.input), pipeline, config, args.threshold)
    predictions.to_csv(args.output, index=False)
    print(f"{len(predictions)} rows predicted -> {args.output}")

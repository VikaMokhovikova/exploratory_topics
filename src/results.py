import os

import pandas as pd
import yaml


def save_scores(path: str, row: dict) -> pd.DataFrame:
    """Appends one run to the CSV at `path` (created if needed) and returns all runs."""
    runs = pd.read_csv(path, dtype={"run": str}) if os.path.exists(path) else pd.DataFrame()
    runs = pd.concat([runs, pd.DataFrame([row])], ignore_index=True)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    runs.to_csv(path, index=False)
    return runs


def save_run(results_dir: str, run: str, config: dict, report: str) -> str:
    """
    Writes one run's report to `results_dir/<run>_<model>.txt`: a header with the data, the
    locked test set, the CV settings and metrics, the model and the tuning, then the report.
    Returns the file path.
    """
    os.makedirs(results_dir, exist_ok=True)
    model_type = config["model"]["type"]
    tuning = config.get("tuning", {})
    header = {
        "run": run,
        "config": config.get("_config_path", "config.yaml"),
        "data": config["data"]["path"],
        "test_set": config["test_set"],
        "cv": config["cv"],
        "preprocessing": {**{k: config["preprocessing"][k] for k in ("encoder", "scaler")},
                          "imputation": config["preprocessing"].get("imputation", {}),
                          "clipping": config["preprocessing"].get("clipping", {"enabled": False})},
        "anomaly": config.get("anomaly", {"method": "none"}),
        "feature_selection": config.get("feature_selection", {"enabled": False}),
        "model": {"type": model_type, "params": config["model"].get("params")},
        "tuning": {k: tuning.get(k) for k in ("enabled", "n_trials", "n_splits", "random_state")},
    }
    path = os.path.join(results_dir, f"{run}_{model_type}.txt")
    with open(path, "w") as f:
        f.write("=" * 80 + "\n" + yaml.safe_dump(header, sort_keys=False) + "=" * 80 + "\n\n" + report)
    return path

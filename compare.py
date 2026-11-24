"""
Compares two runs of the scoreboard with the corrected paired t-test, fold by fold.

    python compare.py 20261124_101500 20261124_102300
    python compare.py <run_a> <run_b> --scoreboard results/adult/runs.csv

Both runs must use the same data, metric and folds (same cv settings), so their fold scores pair up.
"""
import argparse

import pandas as pd

from src.evaluate import corrected_paired_test


def compare_runs(runs: pd.DataFrame, run_a: str, run_b: str) -> dict:
    """Corrected paired t-test of run_a vs run_b on their per-fold selection-metric scores."""
    rows = {}
    for run in (run_a, run_b):
        match = runs[runs["run"] == run]
        if match.empty:
            raise ValueError(f"run {run} is not on the scoreboard")
        rows[run] = match.iloc[0]
    a, b = rows[run_a], rows[run_b]
    if a["data"] != b["data"] or a["metric"] != b["metric"]:
        raise ValueError("the two runs use different data or metrics: their folds don't pair up")
    folds = sorted(c for c in runs.columns if c.startswith("fold_") and pd.notna(a[c]) and pd.notna(b[c]))
    k = len(folds)
    result = corrected_paired_test(a[folds].astype(float), b[folds].astype(float), test_train_ratio=1 / (k - 1))
    return {"metric": a["metric"], "a": float(a["mean"]), "b": float(b["mean"]), **result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Corrected paired t-test between two scoreboard runs.")
    parser.add_argument("run_a")
    parser.add_argument("run_b")
    parser.add_argument("--scoreboard", default="results/runs.csv")
    args = parser.parse_args()

    runs = pd.read_csv(args.scoreboard, dtype={"run": str})
    r = compare_runs(runs, args.run_a, args.run_b)
    print(f"{r['metric']}: {args.run_a} = {r['a']:.3f}   {args.run_b} = {r['b']:.3f}   "
          f"difference {r['mean_diff']:+.4f}   wins {r['wins']}   t = {r['t']:.2f}   p = {r['p_value']:.3f}")

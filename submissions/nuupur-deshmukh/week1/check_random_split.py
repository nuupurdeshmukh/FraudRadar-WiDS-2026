"""Follow-up on Trap 1: random split against time split, with 10 seeds and three datasets.

D1 has very few frauds in validation, so two seeds say little. Every run is reported.
"""

import json
import time

from load_data import HERE, load_train_val

import numpy as np
from run_leakage import score, with_msg
from stubs.baselines import rolling_feature_matrices
from stubs.leakage_guard import inject_trap_random_split
from stubs.splits_and_metrics import concat_streams

SEEDS = [42, 123, 1, 2, 3, 4, 5, 6, 7, 8]


def main():
    path = HERE / "results" / "random_split_check.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    for name in ["D1", "D3", "D4"]:
        if name in results:
            continue
        train, val = load_train_val(name)
        x_train, x_val, _ = rolling_feature_matrices(train, val)
        pool = with_msg(concat_streams(train, val), np.vstack([x_train, x_val]))
        val_ratio = val.num_events / pool.num_events
        runs = {"time_split": [], "random_split": [], "random_val_frauds": []}
        for seed in SEEDS:
            runs["time_split"].append(
                score(with_msg(train, x_train), with_msg(val, x_val), seed)["pr_auc"])
            random_train, random_val, _ = inject_trap_random_split(pool, val_ratio, 0.0, seed)
            runs["random_split"].append(score(random_train, random_val, seed)["pr_auc"])
            runs["random_val_frauds"].append(int(random_val.y.sum()))
        results[name] = runs
        path.write_text(json.dumps(results, indent=1) + "\n")
        print(time.strftime("%H:%M:%S"), name, runs, flush=True)


if __name__ == "__main__":
    main()

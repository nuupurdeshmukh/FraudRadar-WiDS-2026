"""Run Configs A, B and C on every dataset. Safe to stop and start again.

Finished runs are saved in results/ and skipped. Optuna trials are kept in SQLite.
Name datasets to run only those, for example: python run_baselines.py D1 D4
Don't start it twice for the same dataset at the same time.
"""

import json
import os
import sys
import time
import traceback

from load_data import DATA_DIR, HERE, load_train_val

import numpy as np
from stubs import baselines

RESULTS_DIR = HERE / "results"
RUNS_DIR = DATA_DIR / "week1_runs"
SEEDS = [42, 123]
QUEUE = [
    ("D1", "A"), ("D4", "A"), ("D1", "B"), ("D4", "B"),
    ("D3", "A"), ("D2", "A"),
    ("D1", "C"), ("D4", "C"), ("D3", "C"),
    ("D3", "B"), ("D2", "B"), ("D2", "C"),
]


def log(message):
    print(time.strftime("%H:%M:%S"), message, flush=True)


def run(name, config, seed, train, val):
    if config == "A":
        return baselines.run_config_a_feature_only_lgbm(train, val, seed=seed)
    if config == "B":
        return baselines.run_config_b_causal_rolling_lgbm_optuna(
            train, val, n_trials=50, seed=seed,
            storage=f"sqlite:///{(RUNS_DIR / 'optuna.db').as_posix()}",
            study_name=f"{name}_seed{seed}")
    return baselines.run_config_c_static_graphsage(train, val, seed=seed)


def save(run_id, result):
    scores = result.pop("val_probs")
    model = result.pop("model", None)
    np.save(RUNS_DIR / f"{run_id}_val_scores.npy", scores)
    if model is not None:
        result["best_iteration"] = model.best_iteration
    # write to a temp name first so a crash can't leave half a file
    temp = RESULTS_DIR / f"{run_id}.tmp"
    temp.write_text(json.dumps(result, indent=1) + "\n")
    os.replace(temp, RESULTS_DIR / f"{run_id}.json")


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    wanted = sys.argv[1:]
    for name, config in QUEUE:
        if wanted and name not in wanted:
            continue
        todo = [s for s in SEEDS if not (RESULTS_DIR / f"{name}_{config}_{s}.json").exists()]
        if not todo:
            continue
        train, val = load_train_val(name)
        for seed in todo:
            run_id = f"{name}_{config}_{seed}"
            log(f"start {run_id}")
            try:
                result = run(name, config, seed, train, val)
                save(run_id, result)
                log(f"done {run_id} pr_auc={result['val_metrics']['pr_auc']:.4f} "
                    f"seconds={result['train_seconds']:.0f}")
            except Exception:
                log(f"FAILED {run_id}\n{traceback.format_exc()}")
    log("queue finished")


if __name__ == "__main__":
    main()

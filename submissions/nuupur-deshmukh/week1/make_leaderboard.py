"""Build LEADERBOARD.md and the feature importance summary from results/*.json."""

import json

from load_data import DATASETS, HERE

import numpy as np

SEEDS = [42, 123]
CONFIG_NAMES = {
    "A": "A: raw features",
    "B": "B: rolling + Optuna",
    "C": "C: static GraphSAGE",
}


def load_runs(name, config):
    paths = [HERE / "results" / f"{name}_{config}_{seed}.json" for seed in SEEDS]
    return [json.loads(p.read_text()) for p in paths if p.exists()]


def mean_and_spread(values):
    if any(np.isnan(v) for v in values):
        return "n/a"
    # spread is half the gap between the two seeds
    return f"{np.mean(values):.4f} ± {(max(values) - min(values)) / 2:.4f}"


def leaderboard_rows():
    for name in DATASETS:
        for config, label in CONFIG_NAMES.items():
            runs = load_runs(name, config)
            if len(runs) < len(SEEDS):
                yield f"| {name} | {label} | pending ({len(runs)} of 2 seeds done) | | | | |"
                continue
            cells = [mean_and_spread([r["val_metrics"][m] for r in runs])
                     for m in ("pr_auc", "recall_at_1pct", "pr_auc_seen", "pr_auc_unseen")]
            seconds = np.mean([r["train_seconds"] for r in runs])
            yield f"| {name} | {label} | " + " | ".join(cells) + f" | {seconds:.0f} |"


def untuned_rows():
    for name in DATASETS:
        a, b = load_runs(name, "A"), load_runs(name, "B")
        if len(a) < 2 or len(b) < 2:
            yield f"| {name} | pending | | |"
            continue
        yield (f"| {name} | {mean_and_spread([r['val_metrics']['pr_auc'] for r in a])} | "
               f"{mean_and_spread([r['untuned_metrics']['pr_auc'] for r in b])} | "
               f"{mean_and_spread([r['val_metrics']['pr_auc'] for r in b])} |")


def importance_rows():
    for name in DATASETS:
        runs = load_runs(name, "B")
        if not runs:
            yield f"| {name} | pending | |"
            continue
        shares = {}
        for run in runs:
            total = sum(run["feature_importances"].values())
            for feature, gain in run["feature_importances"].items():
                shares[feature] = shares.get(feature, 0) + gain / total / len(runs)
        rolling = {f: s for f, s in shares.items() if not f.startswith("msg_")}
        top = sorted(rolling, key=rolling.get, reverse=True)[:5]
        yield (f"| {name} | {100 * sum(rolling.values()):.0f}% | "
               + ", ".join(f"{f} ({100 * rolling[f]:.0f}%)" for f in top) + " |")


def main():
    lines = [
        "# Validation leaderboard",
        "",
        "Mean of seeds 42 and 123, ± half the gap between them. Validation split only.",
        "",
        "| Data | Config | PR-AUC | Recall@1% | Seen PR-AUC | Unseen PR-AUC | Seconds |",
        "| --- | --- | --- | --- | --- | --- | --- |",
        *leaderboard_rows(),
        "",
        "n/a means that group has no fraud in validation, so PR-AUC is undefined.",
        "",
        "## Feature gain and tuning gain (PR-AUC)",
        "",
        "| Data | A | B features, A settings | B tuned |",
        "| --- | --- | --- | --- |",
        *untuned_rows(),
        "",
        "## Share of Config B's split gain from rolling features",
        "",
        "| Data | All rolling | Top five |",
        "| --- | --- | --- |",
        *importance_rows(),
    ]
    (HERE / "LEADERBOARD.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines).encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()

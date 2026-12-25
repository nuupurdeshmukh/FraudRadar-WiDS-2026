"""Draw the D1 leakage bar chart from results/leakage_D1.json."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
BARS = {
    "clean": "Clean causal\npipeline",
    "trap1_random_split": "Trap 1:\nrandom split",
    "trap2_pre_update": "Trap 2:\nupdate before predict",
    "trap3_full_timeline": "Trap 3:\nfull-timeline stats",
}


def main():
    data = json.loads((HERE / "results" / "leakage_D1.json").read_text())
    scores = np.array([[run["pr_auc"] for run in data["runs"][name].values()] for name in BARS])
    means = scores.mean(axis=1)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(range(len(BARS)), means, width=0.5, color=["#8a8984"] + ["#2a78d6"] * 3)
    for i, seed_scores in enumerate(scores):
        ax.scatter([i, i], seed_scores, s=22, color="#1a1a19", edgecolor="white", zorder=3,
                   label="Seeds 42 and 123" if i == 0 else None)
        label = f"{means[i]:.3f}"
        if i > 0:
            label += f"\n({means[i] - means[0]:+.3f})"
        ax.text(i, seed_scores.max() + 0.02, label, ha="center", va="bottom")
    ax.set_xticks(range(len(BARS)), BARS.values())
    ax.set_ylim(0, scores.max() + 0.17)
    ax.set_ylabel("Validation PR-AUC")
    ax.set_title("D1 (Wikipedia): inflation from each planted leak", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    (HERE / "figures").mkdir(exist_ok=True)
    fig.savefig(HERE / "figures" / "d1_leakage.png", dpi=160)


if __name__ == "__main__":
    main()

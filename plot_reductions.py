import csv
import os

import matplotlib
matplotlib.use("Agg")   # save the figures as files without opening windows
import matplotlib.pyplot as plt

# Figure that compares the reduction methods of a task: mean CV score of the best model of every
# reduction method, with the standard deviation of the folds as error bar.
# It reads the CSV saved by reduction_tests() in utils.py, so main.py must be run first.

TASKS = {"regression": ("cv_rmse", "CV RMSE (lower is better)"),
         "classification": ("cv_accuracy", "CV accuracy (higher is better)")}
QUANTUM = ("QKPCA_ANGLE", "QKPCA_ZZ")
COLORS = {"Classical": "#257de0", "Quantum": "#f47230"}
TEXT, GRID = "#333333", "#e3e3e3"


def plot_reductions(task, folder="results"):
    metric, label = TASKS[task]
    path = os.path.join(folder, f"{task}_reduction_tests.csv")
    if not os.path.exists(path):
        print(f"{path} not found, run main.py first")
        return
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    names = [r["method"].rsplit("_n", 1)[0] for r in rows]
    means = [float(r[f"mean_{metric}"]) for r in rows]
    stds = [float(r[f"std_{metric}"]) for r in rows]
    groups = ["Quantum" if n in QUANTUM else "Classical" for n in names]

    fig, ax = plt.subplots(figsize=(7, 3.6))
    positions = list(range(len(names)))
    for group, color in COLORS.items():
        idx = [i for i, g in enumerate(groups) if g == group]
        ax.errorbar([positions[i] for i in idx], [means[i] for i in idx], yerr=[stds[i] for i in idx],
                    fmt="o", color=color, ecolor=color, elinewidth=2, capsize=4, markersize=8, label=group)
    for x, m, s in zip(positions, means, stds):
        ax.annotate(f"{m:.3f}", (x, m), xytext=(8, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=8, color=TEXT)

    ax.set_xticks(positions, names, color=TEXT, fontsize=9)
    ax.set_ylabel(label, color=TEXT, fontsize=9)
    ax.set_title(f"{task.capitalize()}: best model of every reduction method (mean ± std of the 10 folds)",
                 color=TEXT, fontsize=10, loc="left")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT, labelsize=8)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1, 1))
    fig.tight_layout()

    out = os.path.join(folder, f"{task}_reductions.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    for task in TASKS:
        plot_reductions(task)
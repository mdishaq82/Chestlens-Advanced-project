"""Render a GitHub-ready performance plot from the released held-out predictions."""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve
from src.chestlens.common import ART, LABELS, ROOT


def main():
    saved = np.load(ART / "predictions.npz")
    labels = saved["test_labels"]
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.4), sharex=True, sharey=True)
    fig.patch.set_facecolor("#f6f8f6")
    for i, (label, ax) in enumerate(zip(LABELS, axes.flat)):
        y = labels[:, i]
        for field, title, color in [
            ("test_scores", "DenseNet121", "#006855"),
            ("baseline_test_scores", "Logistic regression", "#b75e24"),
        ]:
            precision, recall, _ = precision_recall_curve(y, saved[field][:, i])
            ax.step(recall, precision, where="post", label=title, color=color, lw=1.55)
        ax.axhline(
            y.mean(), ls="--", lw=1.1, color="#65727a", label="Finding prevalence"
        )
        ax.set(xlim=(0, 1), ylim=(0, 1.025))
        ax.set_title(
            f"{label}   ·   {int(y.sum())} positive",
            loc="left",
            fontsize=12,
            fontweight="semibold",
        )
        ax.grid(alpha=0.16)
        ax.spines[["right", "top"]].set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("Recall")
    for ax in axes[:, 0]:
        ax.set_ylabel("Precision")
    fig.suptitle(
        "Precision and recall on held-out NIH chest X-rays",
        x=0.075,
        y=0.975,
        ha="left",
        fontsize=19,
        fontweight="semibold",
    )
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        names,
        loc="upper left",
        bbox_to_anchor=(0.066, 0.927),
        frameon=False,
        ncol=3,
    )
    fig.subplots_adjust(
        left=0.075, right=0.975, top=0.81, bottom=0.09, hspace=0.40, wspace=0.23
    )
    fig.savefig(ROOT / "docs/test-performance.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    main()

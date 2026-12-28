import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd

from config import data_dir


def main():
    original = pd.read_csv(data_dir / "matched_dose.csv")
    extension = pd.read_csv(data_dir / "matched_stress.csv")
    shuffled = extension.loc[extension.kind == "shuffle"].sort_values("run")
    assert shuffled.run.tolist() == list(range(100))
    curves = shuffled[["auc0", "auc25", "auc50", "auc98"]].to_numpy()

    def pivot(field):
        return original.pivot(index="seed", columns="exposed", values=field).sort_index().to_numpy()

    reported = pivot("real")
    assert reported.shape == (10, 4)
    np.testing.assert_allclose(pivot("fake"), curves[:10], atol=1e-12, rtol=0)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.titlesize": 9.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "axes.spines.right": False, "axes.spines.top": False, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.1), sharey=True)
    fig.subplots_adjust(left=.092, right=.985, bottom=.19, top=.86, wspace=.14)
    x = np.array([0, 25, 50, 98])
    panels = [
        (reported, "#1f4e9c", "A   Reported PD status (10 runs)", "o", .23),
        (curves, "#a94612", "B   Permuted labels (100 runs)", "^", .075),
    ]
    for ax, (values, color, title, marker, opacity) in zip(axes, panels):
        ax.set_title(title, loc="left", weight="bold", pad=9)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e5e9ef", lw=.5)
        ax.set(ylim=(.25, 1.015), xlim=(-10, 108), xticks=x, yticks=np.arange(.3, 1.01, .1))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        ax.axhline(.5, color="#565d66", lw=.9, ls=(0, (3, 3)), zorder=1)
        ax.plot(x, values.T, color=color, alpha=opacity, lw=.65, zorder=2)
        average = values.mean(axis=0)
        ax.plot(x, average, color=color, lw=2, marker=marker, ms=5.3,
                markeredgecolor="white", markeredgewidth=.6, zorder=3)
        for i, (xx, yy) in enumerate(zip(x, average)):
            dy = 10 if i != 3 else -12
            ax.annotate(f"{yy:.3f}", (xx, yy), xytext=(0, dy), textcoords="offset points",
                        ha="center", va="center", weight="bold", fontsize=8, color=color,
                        bbox=dict(boxstyle="round,pad=.1", fc="white", ec="none", alpha=.88))
        ax.tick_params(length=3, color="#747982")
        for spine in ["left", "bottom"]:
            ax.spines[spine].set_color("#9ba4b0")
    axes[0].set_ylabel("ROC-AUC")
    fig.supxlabel("Test accounts with an earlier month in training (out of 98)", fontsize=9, y=.035)
    output = data_dir.parent / "figures" / "overlap_100.pdf"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, metadata={"Title": "Last-month classification by account overlap",
                                  "CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()

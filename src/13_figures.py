import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import data_dir

fig_dir = data_dir.parent / "figures"
real_colour, fake_colour, grey = "#1f4e9c", "#c46a1a", "#6b6b6b"

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlelocation": "left", "legend.frameon": False, "pdf.fonttype": 42,
    "savefig.bbox": "tight", "savefig.dpi": 400,
})


def chance(ax, x=0.98, ha="right"):
    ax.axhline(0.5, color=grey, lw=0.8, ls=":", zorder=0)
    ax.text(x, 0.5, "chance", transform=ax.get_yaxis_transform(), color=grey, fontsize=7,
            ha=ha, va="top")


def dose_figure():
    dose = pd.read_csv(data_dir / "matched_dose.csv")
    dose["pct"] = dose["exposed"] * 100
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for col, colour, marker, ls, label in [("real", real_colour, "o", "-", "reported PD status"),
                                           ("fake", fake_colour, "^", "--", "shuffled labels")]:
        for _, run in dose.groupby("seed"):
            ax.plot(run["pct"], run[col], color=colour, lw=0.6, alpha=0.25, ls=ls)
        mean = dose.groupby("pct")[col].mean()
        ax.plot(mean.index, mean.values, color=colour, lw=2, ls=ls, marker=marker, ms=5)
        ax.text(103, mean.values[-1] + (0.025 if col == "fake" else -0.025), label,
                color=colour, fontsize=8, va="center")
    ax.set_xticks([0, 25, 50, 100])
    ax.set_xlim(-4, 102)
    ax.set_ylim(0.28, 1.0)
    chance(ax)
    ax.set_xlabel("Test participants with an earlier month in training (%)")
    ax.set_ylabel("ROC AUC on their last month")
    ax.set_title("Seeing a participant before raises AUC, whatever the labels")
    return fig


def bars_figure():
    bars = pd.read_csv(data_dir / "leakage_bars.csv")
    null = pd.read_csv(data_dir / "grouped_null.csv")["null_auc"]
    lo, hi = np.percentile(null, [2.5, 97.5])
    fig, ax = plt.subplots(figsize=(3.5, 3))
    x = np.arange(len(bars))
    ax.fill_between([0.75, 1.25], lo, hi, color=grey, alpha=0.2, lw=0, label="95% range, shuffled PD labels")
    for col, colour, marker, dx, label in [("real", real_colour, "o", -0.08, "reported PD status"),
                                           ("fake", fake_colour, "^", 0.08, "random labels")]:
        ax.scatter(x + dx, bars[col], color=colour, marker=marker, s=40, zorder=3, label=label)
        for xi, v in zip(x + dx, bars[col]):
            ax.text(xi + 2 * dx, v + 0.04 * (dx > 0), f"{v:.2f}", color=colour, fontsize=7,
                    va="center", ha="right" if dx < 0 else "left")
    ax.set_xticks(x, ["records split\n(same person in both)", "people split\n(no overlap)"])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(0.2, 1.05)
    chance(ax, x=0.02, ha="left")
    ax.set_ylabel("ROC AUC")
    ax.set_title("High scores need the same person in train and test")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=7)
    return fig


def thresholds_figure():
    th = pd.read_csv(data_dir / "thresholds.csv")
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    ax.plot(th["min_keys"], th["auc"], color=real_colour, marker="o", ms=5, lw=1.2)
    ax.set_xscale("log")
    ax.set_xticks(th["min_keys"], [f"{k:,}\nn={n}" for k, n in zip(th["min_keys"], th["n"])])
    ax.minorticks_off()
    ax.set_ylim(0.3, 0.8)
    chance(ax)
    ax.set_xlabel("Minimum keystrokes per participant")
    ax.set_ylabel("Person-wise ROC AUC")
    ax.set_title("No cut-off reveals a clear PD signal")
    return fig


if __name__ == "__main__":
    fig_dir.mkdir(exist_ok=True)
    for name, make in [("matched_dose", dose_figure), ("leakage_bars", bars_figure),
                       ("thresholds", thresholds_figure)]:
        fig = make()
        fig.savefig(fig_dir / f"{name}.pdf")
        plt.close(fig)
        print("saved", fig_dir / f"{name}.pdf")

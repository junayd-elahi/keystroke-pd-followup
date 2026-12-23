import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import data_dir

fig_dir = data_dir.parent / "figures"
real_colour, fake_colour, grey = "#1f4e9c", "#b5541c", "#6b6b6b"
rng = np.random.default_rng(0)

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlelocation": "left", "legend.frameon": False, "pdf.fonttype": 42,
    "savefig.bbox": "tight", "savefig.dpi": 400,
})


def chance(ax):
    ax.axvline(0.5, color=grey, lw=0.8, ls="--", zorder=0)


def strip(ax, y, values, colour, marker):
    values = np.asarray(values)
    ax.scatter(values, y + rng.uniform(-0.18, 0.18, len(values)), s=8, color=colour, alpha=0.5, lw=0)
    ax.scatter(values.mean(), y, s=60, color=colour, marker=marker, zorder=3, edgecolor="white", lw=0.6)
    ax.text(1.02, y, f"{values.mean():.3f}", transform=ax.get_yaxis_transform(), color=colour,
            fontsize=9, fontweight="bold", va="center")


def leakage_figure():
    record = pd.read_csv(data_dir / "record_splits.csv")
    subject = pd.read_csv(data_dir / "leakage_bars.csv")["auc"]
    null = pd.read_csv(data_dir / "grouped_null.csv")["null_auc"]
    rows = [("Record-wise\nreported PD", record.loc[record["labels"] == "reported", "auc"], real_colour, "o"),
            ("Record-wise\npermuted", record.loc[record["labels"] == "permuted", "auc"], fake_colour, "^"),
            ("Subject-wise\nreported PD", subject, real_colour, "o"),
            ("Subject-wise\npermuted", null, fake_colour, "^")]
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    for i, (_, values, colour, marker) in enumerate(rows):
        strip(ax, len(rows) - 1 - i, values, colour, marker)
    ax.axhline(1.5, color=grey, lw=0.5)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1])
    ax.set_xlim(0.2, 1.0)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    chance(ax)
    ax.set_xlabel("ROC-AUC")
    ax.set_title("Random forest performance by validation split")
    return fig


def dose_figure():
    dose = pd.read_csv(data_dir / "matched_dose.csv")
    dose["shown"] = dose["exposed"].map({0.0: 0, 0.25: 25, 0.5: 50, 1.0: 98})
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    for col, colour, marker, ls, label, dy in [("real", real_colour, "o", "-", "Reported PD status", -0.035),
                                               ("fake", fake_colour, "^", "--", "Permuted labels", 0.035)]:
        for _, run in dose.groupby("seed"):
            ax.plot(run["shown"], run[col], color=colour, lw=0.6, alpha=0.25, ls=ls)
        mean = dose.groupby("shown")[col].mean()
        ax.plot(mean.index, mean.values, color=colour, lw=2, ls=ls, marker=marker, ms=5, label=label)
        for x, v in mean.items():
            ax.text(x, v + dy, f"{v:.3f}", color=colour, fontsize=8, fontweight="bold", ha="center", va="center")
    ax.axhline(0.5, color=grey, lw=0.8, ls="--", zorder=0)
    ax.set_xticks([0, 25, 50, 98])
    ax.set_xlim(-4, 102)
    ax.set_ylim(0.28, 1.0)
    ax.set_xlabel("Test participants with an earlier month in training (out of 98)")
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Last-month classification by participant overlap")
    ax.legend(loc="upper left", ncol=2)
    return fig


def thresholds_figure():
    th = pd.read_csv(data_dir / "thresholds.csv")
    groups = list(th.groupby(["min_keys", "pd", "hc"]))
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    for i, ((keys, pd_n, hc_n), g) in enumerate(groups):
        y = len(groups) - 1 - i
        ax.plot([g["auc"].min(), g["auc"].max()], [y, y], color=real_colour, lw=0.8, alpha=0.6)
        ax.scatter(g["auc"], y + rng.uniform(-0.12, 0.12, len(g)), s=8, color=real_colour, alpha=0.5, lw=0)
        ax.scatter(g["auc"].mean(), y, s=60, marker="D", color=real_colour, zorder=3, edgecolor="white", lw=0.6)
        ax.text(1.02, y, f"{g['auc'].mean():.3f}", transform=ax.get_yaxis_transform(), color=real_colour,
                fontsize=9, fontweight="bold", va="center")
    ax.set_yticks(range(len(groups)),
                  [f"{k:,} keys  ({p} PD / {h} controls)" for (k, p, h), _ in groups][::-1])
    main = [k for (k, _, _), _ in groups].index(2000)
    ax.get_yticklabels()[len(groups) - 1 - main].set_fontweight("bold")
    ax.set_xlim(0.40, 0.65)
    chance(ax)
    ax.set_xlabel("ROC-AUC")
    ax.set_title("Participant-level ROC-AUC by keystroke threshold")
    return fig


if __name__ == "__main__":
    fig_dir.mkdir(exist_ok=True)
    for name, make in [("leakage_bars", leakage_figure), ("matched_dose", dose_figure),
                       ("thresholds", thresholds_figure)]:
        fig = make()
        fig.savefig(fig_dir / f"{name}.pdf")
        plt.close(fig)
        print("saved", fig_dir / f"{name}.pdf")

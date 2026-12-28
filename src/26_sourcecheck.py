from io import StringIO

import pandas as pd

from config import data_dir


def main():
    keys = pd.read_pickle(data_dir / "keys_clean.pkl")
    directions = {"LL", "LR", "RL", "RR", "LS", "SL", "RS", "SR", "SS"}
    if not set(keys.Direction.unique()).issubset(directions):
        raise ValueError("Unexpected direction code. Inspect locally before exporting.")
    if not set(keys.Hand.unique()).issubset({"L", "R", "S"}):
        raise ValueError("Unexpected keyboard-side code. Inspect locally before exporting.")

    latency = keys.Latency
    rows = keys.Direction.isin(["LR", "RL", "LL", "RR"])
    usable = keys.loc[rows, "Latency"]
    by_direction = keys.groupby("Direction").Latency.agg(["max", "size"]).sort_values("size")
    cap_counts = [(ms, int((keys[latency <= ms].groupby("User").size() >= 2000).sum()))
                  for ms in (1000, 2000)]
    report = StringIO()
    print("max latency", latency.max(), "over1s", int((latency > 1000).sum()),
          "over2s", int((latency > 2000).sum()), file=report)
    print(by_direction.to_string(), file=report)
    print("usable latency max", usable.max(), file=report)
    print("over1 s contribute to hold", int(((latency > 1000) & keys.Hand.isin(["L", "R"])).sum()),
          file=report)
    print("1,2s volume thresholds", cap_counts, file=report)
    print("space to directions", keys.loc[rows, "Hand"].value_counts().to_dict(), file=report)
    print("timing thresholds", keys.Hold.max(), usable.quantile([.9, .99, .999]).to_list(),
          file=report)

    print(report.getvalue(), end="")
    (data_dir / "sourcecheck.log").write_text(report.getvalue(), encoding="utf-8")


if __name__ == "__main__":
    main()

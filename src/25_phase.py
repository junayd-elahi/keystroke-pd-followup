import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from config import data_dir

TICK = 15.625
BINS = 32
DRAWS = 6


def matches(matrix, standardise=True):
    first, last = np.split(matrix, 2)
    if standardise:
        variance = first.var(axis=0)
        assert (variance > 0).all()
        distance = cdist(last, first, "seuclidean", V=variance)
    else:
        distance = cdist(last, first)
    return distance.argmin(axis=1) == np.arange(len(first))


def summaries(values, codes, categories, position, n_months):
    parts = []
    for category in categories:
        use = codes == category
        stats = pd.Series(values[use]).groupby(position[use]).agg(["mean", "std", "median"])
        assert np.array_equal(stats.index, np.arange(n_months))
        parts.append(stats.to_numpy())
    result = np.hstack(parts)
    assert np.isfinite(result).all()
    return result


def main():
    months = pd.read_pickle(data_dir / "features_month.pkl").sort_index()
    assert months.shape == (378, 18) and months.index.is_unique
    groups = months.groupby(level=0)
    first, last = groups.head(1), groups.tail(1)
    endpoints = first.index.append(last.index)
    assert len(first) == 98 and endpoints.is_unique
    assert first.index.get_level_values(0).equals(last.index.get_level_values(0))

    keys = pd.read_pickle(data_dir / "keys_clean.pkl")
    month = pd.MultiIndex.from_arrays([keys.User, keys.Date.str[:4]])
    eligible = month.isin(months.index)
    codes = endpoints.get_indexer(month[eligible])
    take = codes >= 0
    position = codes[take]
    side = keys.Hand.to_numpy()[eligible][take]
    direction = keys.Direction.to_numpy()[eligible][take]
    hold = keys.Hold.to_numpy()[eligible][take]
    latency = keys.Latency.to_numpy()[eligible][take]
    del keys, month, eligible

    rng = np.random.default_rng(1)
    rows = []
    for draw in range(DRAWS + 1):
        x, y = hold, latency
        if draw > 0:
            x = hold + rng.uniform(-TICK / 2, TICK / 2, len(codes))[take]
            y = latency + rng.uniform(-TICK / 2, TICK / 2, len(codes))[take]

        bins = (np.mod(x + 0.5, TICK) * BINS / TICK).astype(int)
        counts = np.bincount(position * BINS + bins, minlength=len(endpoints) * BINS)
        counts = counts.reshape(len(endpoints), BINS)
        timer = matches(np.sqrt(counts / counts.sum(axis=1, keepdims=True)), False)
        holds = summaries(x, side, ["L", "R"], position, len(endpoints))
        times = summaries(y, direction, ["LL", "LR", "RL", "RR"], position, len(endpoints))
        full = matches(np.hstack([holds, times]))
        if draw == 0:
            original = full.copy()
            assert np.array_equal(original, matches(pd.concat([first, last]).to_numpy()))
        rows.append([draw, timer.sum(), full.sum(), (original != full).sum(),
                     (timer & full).sum(), matches(holds).sum(), matches(times).sum()])

    table = pd.DataFrame(rows, columns=[
        "draw", "timer_correct", "all18_correct", "changed_correctness_from_original",
        "both_correct", "hold_only", "latency_only",
    ])
    print(table.to_string(index=False))
    table.to_csv(data_dir / "phase.csv", index=False)


if __name__ == "__main__":
    main()

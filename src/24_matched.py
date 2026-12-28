import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.spatial.distance import cdist
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold

from config import data_dir

LEVELS = (0, 0.25, 0.5, 1)
RUNS = {"shuffle": 100, "fourfactor": 50, "rank1": 20, "noise": 20}
COLUMNS = ["kind", "run", "fold_seed", "match", "auc0", "auc25", "auc50", "auc98"]


def fold_auc(train_x, train_y, test_x, test_y):
    model = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=1)
    model.fit(train_x, train_y)
    scores = model.predict_proba(test_x)[:, list(model.classes_).index(1)]
    difference = scores[test_y == 1, None] - scores[test_y == 0]
    assert difference.size > 0
    return 0.5 + 0.5 * np.sign(difference).mean()


def simulate(run, kind):
    rng = np.random.default_rng(73000 + run)
    loadings = rng.standard_normal((4, 18))
    loadings /= np.sqrt((loadings ** 2).sum(axis=0))
    stable = 0.8 * (rng.normal(size=(98, 4)) @ loadings) + 0.6 * rng.normal(size=(98, 18))
    errors = rng.normal(size=(2, 98, 18))
    first, last = stable + np.sqrt(0.07 / 0.93) * errors
    if kind == "noise":
        first, last = errors
    elif kind == "rank1":
        first, last = np.repeat(np.stack((first, last))[:, :, :1], 18, axis=2)
    labels = rng.permutation(np.r_[np.ones(76, dtype=int), np.zeros(22, dtype=int)])
    return first, last, labels


def one_run(kind, run, first, last, status):
    seed = run % 10
    if kind == "shuffle":
        labels = np.random.default_rng(100 + run).permutation(status)
    else:
        first, last, labels = simulate(run, kind)

    distances = cdist(last, first, "seuclidean", V=first.var(axis=0, ddof=1))
    match_rate = np.mean(distances.argmin(axis=1) == np.arange(len(first)))
    rng = np.random.default_rng(seed)
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    counts = np.zeros(4, dtype=int)
    folds = []
    for train, test in cv.split(first, labels, np.arange(len(labels))):
        available = train.copy()
        plan = []
        for incoming in rng.permutation(test):
            donor = rng.choice(available[labels[available] == labels[incoming]])
            plan.append((donor, incoming))
            available = available[available != donor]

        scores = []
        for j, fraction in enumerate(LEVELS):
            n = round(fraction * len(test))
            counts[j] += n
            replacements = dict(plan[:n])
            chosen = np.array([replacements.get(i, i) for i in train])
            assert np.array_equal(labels[train], labels[chosen])
            assert len(np.unique(chosen)) == len(train)
            assert len(np.intersect1d(chosen, test)) == n
            scores.append(fold_auc(first[chosen], labels[train], last[test], labels[test]))
        folds.append(scores)

    assert counts.tolist() == [0, 25, 50, 98]
    return [kind, run, seed, match_rate, *np.mean(folds, axis=0)]


def main():
    months = pd.read_pickle(data_dir / "features_month.pkl").sort_index()
    users = pd.read_pickle(data_dir / "users_clean.pkl").set_index("User")
    assert months.shape == (378, 18) and months.index.is_unique
    assert np.isfinite(months.to_numpy()).all()
    groups = months.groupby(level=0)
    assert groups.size().min() >= 2
    first, last = groups.first(), groups.last()
    assert len(first) == 98 and first.index.equals(last.index)
    raw_labels = users.loc[first.index, "Parkinsons"]
    assert raw_labels.isin(["True", "False"]).all()
    status = raw_labels.eq("True").to_numpy(dtype=int)
    assert status.sum() == 76
    jobs = [(kind, run) for run in range(100) for kind, n in RUNS.items() if run < n]
    rows = Parallel(n_jobs=int(os.getenv("WORKERS", "3")), verbose=5)(
        delayed(one_run)(kind, run, first.to_numpy(), last.to_numpy(), status)
        for kind, run in jobs
    )
    table = pd.DataFrame(rows, columns=COLUMNS)
    observed = table.loc[table.kind == "shuffle", COLUMNS[-4:]].to_numpy()
    assert observed.shape == (100, 4) and np.isfinite(observed).all()
    print("Mean shuffled AUC at 0, 25, 50 and 98 accounts", observed.mean(axis=0))
    print("Increased at every step", (np.diff(observed, axis=1) > 0).all(axis=1).sum())
    print("Full overlap above zero overlap", (observed[:, 3] > observed[:, 0]).sum())
    table.to_csv(data_dir / "matched_stress.csv", index=False)


if __name__ == "__main__":
    main()

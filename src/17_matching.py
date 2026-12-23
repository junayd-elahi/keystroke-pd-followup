from importlib import import_module
import numpy as np
import pandas as pd
from config import data_dir
features = import_module("03_features").features

PERMS = 19999
SUBSAMPLE_REPEATS = 200
win = pd.read_pickle(data_dir / "features_month.pkl").sort_index()
person_feats = pd.read_pickle(data_dir / "features_person.pkl")
users = pd.read_pickle(data_dir / "users_clean.pkl").set_index("User")
keys = pd.read_pickle(data_dir / "keys_clean.pkl")
keys["Month"] = keys["Date"].str[:4]
is_pd = users["Parkinsons"] == "True"
rng = np.random.default_rng(0)


def standardise(x, ref):
    return (x - ref.mean(0)) / ref.std(0)


def distances(a, b):
    return np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))


first = win.groupby(level="User").head(1)
last = win.groupby(level="User").tail(1)
people = first.index.get_level_values("User")
ref = first.to_numpy()
d = distances(standardise(last.to_numpy(), ref), standardise(ref, ref))
rank = (d < np.diag(d)[:, None]).sum(1) + 1
same = is_pd.loc[people].to_numpy()
d_same = np.where(same[:, None] == same[None], d, np.inf)
matching = pd.DataFrame([
    ("first to last, all candidates", (rank == 1).sum(), len(d), 1 / len(d)),
    ("first to last, same status only", (d_same.argmin(1) == np.arange(len(d))).sum(), len(d),
     np.mean(1 / np.where(same, same.sum(), (~same).sum()))),
    ("failed, correct account second", (rank == 2).sum(), (rank > 1).sum(), np.nan),
    ("failed, correct account third to fifth", ((rank >= 3) & (rank <= 5)).sum(), (rank > 1).sum(), np.nan),
    ("failed, correct account below fifth", (rank > 5).sum(), (rank > 1).sum(), np.nan),
], columns=["test", "count", "of", "chance_rate"])

x = standardise(person_feats.to_numpy(), person_feats.to_numpy())
dp = distances(x, x)
np.fill_diagonal(dp, np.inf)
nearest = dp.argmin(1)
label = is_pd.loc[person_feats.index].to_numpy()
n_pd, n = label.sum(), len(label)
expected = (n_pd * (n_pd - 1) + (n - n_pd) * (n - n_pd - 1)) / (n - 1)
observed = (label == label[nearest]).sum()
null = np.array([(p == p[nearest]).sum() for p in (rng.permutation(label) for _ in range(PERMS))])
p_two_sided = (1 + (np.abs(null - expected) >= abs(observed - expected)).sum()) / (PERMS + 1)
matching.loc[len(matching)] = ("participants sharing the nearest neighbour's status", observed, n, expected / n)
print(matching.to_string(index=False))
print(f"expected {expected:.1f}, two-sided p = {p_two_sided:.3f}")
matching.to_csv(data_dir / "matching.csv", index=False)

counts = keys.groupby(["User", "Month"]).size()
month_number = lambda idx: (idx.get_level_values("Month").str[:2].astype(int) * 12
                            + idx.get_level_values("Month").str[2:].astype(int)).to_numpy()
accounts = pd.DataFrame({
    "correct": rank == 1,
    "first_month_keys": counts.loc[first.index].to_numpy(),
    "last_month_keys": counts.loc[last.index].to_numpy(),
    "eligible_months": win.groupby(level="User").size().loc[people].to_numpy(),
    "months_first_to_last": month_number(last.index) - month_number(first.index),
}, index=people)
table4 = accounts.groupby("correct").quantile([0.25, 0.5, 0.75]).T
print(table4.round(0))
accounts.to_csv(data_dir / "matching_accounts.csv")

medians = accounts.groupby("correct")["first_month_keys"].median().astype(int)
big_n, small_n = medians[True], medians[False]
scaled_first = standardise(ref, ref)
scaled_last = standardise(last.to_numpy(), ref)
rows = []
for i, user in enumerate(people):
    if accounts.loc[user, "first_month_keys"] < big_n:
        continue
    month_keys = keys[(keys["User"] == user) & (keys["Month"] == first.index[i][1])]
    hits = {big_n: 0, small_n: 0}
    for _ in range(SUBSAMPLE_REPEATS):
        sample = month_keys.iloc[rng.choice(len(month_keys), big_n, replace=False)]
        for size in hits:
            candidate = scaled_first.copy()
            new = features(sample.iloc[:size], ["User"]).loc[user, first.columns].to_numpy()
            candidate[i] = standardise(new, ref)
            hits[size] += distances(scaled_last[[i]], candidate).argmin() == i
    rows.append({"User": user, "originally_correct": rank[i] == 1,
                 f"correct_at_{big_n}": hits[big_n] / SUBSAMPLE_REPEATS,
                 f"correct_at_{small_n}": hits[small_n] / SUBSAMPLE_REPEATS})
subsample = pd.DataFrame(rows)
print(f"{len(subsample)} accounts with {big_n}+ first-month keystrokes "
      f"({subsample['originally_correct'].sum()} correct, {(~subsample['originally_correct']).sum()} incorrect)")
print(subsample.drop(columns=["User", "originally_correct"]).mean().round(4))
subsample.to_csv(data_dir / "matching_subsample.csv", index=False)

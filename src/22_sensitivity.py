from importlib import import_module
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import pairwise_distances, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from config import data_dir
features = import_module("03_features").features

SEEDS = 1000
win = pd.read_pickle(data_dir / "features_month.pkl").sort_index()
users = pd.read_pickle(data_dir / "users_clean.pkl").set_index("User")
keys = pd.read_pickle(data_dir / "keys_clean.pkl")
who = win.index.get_level_values("User").to_numpy()
real = (users.loc[who, "Parkinsons"] == "True").astype(int).to_numpy()
model = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1)

rows = []
for seed in range(SEEDS):
    weight = 0
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(win, real):
        absent = ~np.isin(who[te], who[tr])
        case, control = absent[real[te] == 1], absent[real[te] == 0]
        weight += case.sum() * control.sum() / (len(case) * len(control)) / 5
    rows.append({"seed": seed, "both_absent_weight": weight})
coverage = pd.DataFrame(rows)
print(f"{SEEDS} record-wise allocations: median weight {100 * coverage['both_absent_weight'].median():.2f}%, "
      f"max {100 * coverage['both_absent_weight'].max():.2f}%, none in {(coverage['both_absent_weight'] == 0).sum()}")
coverage.to_csv(data_dir / "record_coverage.csv", index=False)

keys["Month"] = keys["Date"].str[:4]
unique = keys.drop_duplicates(subset=[c for c in keys.columns if c != "Month"])
n = unique.groupby(["User", "Month"]).size()
win_unique = features(unique.set_index(["User", "Month"]).loc[n[n >= 500].index].reset_index(), ["User", "Month"]).dropna()
months = win_unique.groupby(level="User").size()
win_unique = win_unique[win_unique.index.get_level_values("User").isin(months[months >= 2].index)].sort_index()
assert win_unique.index.equals(win.index)

x = StandardScaler().fit_transform(win_unique)
d = pairwise_distances(x)
np.fill_diagonal(d, np.inf)
first = win_unique.groupby(level="User").head(1).droplevel("Month")
last = win_unique.groupby(level="User").tail(1).droplevel("Month")
scaler = StandardScaler().fit(first)
d_first = pairwise_distances(scaler.transform(last), scaler.transform(first))


def matched_auc(y, frac, seed):
    ids = y.index
    rng = np.random.default_rng(seed)
    aucs = []
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(ids, y, ids):
        train_ids, test_ids = ids[tr], ids[te]
        swaps, used = [], set()
        for t in rng.permutation(test_ids):
            d = rng.choice([d for d in train_ids if y[d] == y[t] and d not in used])
            used.add(d)
            swaps.append((d, t))
        X = first.loc[train_ids].copy()
        for d, t in swaps[:round(frac * len(test_ids))]:
            X.loc[d] = first.loc[t]
        model.fit(X, y.loc[train_ids])
        aucs.append(roc_auc_score(y.loc[test_ids], model.predict_proba(last.loc[test_ids])[:, 1]))
    return np.mean(aucs)


label = (users.loc[first.index, "Parkinsons"] == "True").astype(int)
rows = []
for seed in range(10):
    fake = pd.Series(np.random.default_rng(100 + seed).permutation(label.to_numpy()), index=label.index)
    for frac in [0, 0.5]:
        rows.append({"seed": seed, "exposed": frac, "real": matched_auc(label, frac, seed), "fake": matched_auc(fake, frac, seed)})
dose = pd.DataFrame(rows)
duplicates = pd.DataFrame([
    {"check": "extra copies removed", "value": len(keys) - len(unique)},
    {"check": "same months kept", "value": win_unique.index.equals(win.index)},
    {"check": "nearest month from the same account", "value": (who[d.argmin(1)] == who).sum()},
    {"check": "first to last matched", "value": (d_first.argmin(1) == np.arange(len(first))).sum()},
    {"check": "reported, 0 represented", "value": dose.loc[dose["exposed"] == 0, "real"].mean()},
    {"check": "reported, 50 represented", "value": dose.loc[dose["exposed"] == 0.5, "real"].mean()},
    {"check": "permuted, 0 represented", "value": dose.loc[dose["exposed"] == 0, "fake"].mean()},
    {"check": "permuted, 50 represented", "value": dose.loc[dose["exposed"] == 0.5, "fake"].mean()},
])
print(duplicates.to_string(index=False))
duplicates.to_csv(data_dir / "duplicates_check.csv", index=False)

mild = users.index[(users["Levadopa"] == "False")
                   & ((users["Parkinsons"] == "False") | (users["Impact"] == "Mild"))]
top = pd.DataFrame([
    {"sample": "all retained events", "share": keys["Hold"].value_counts().head(13).sum() / len(keys)},
    {"sample": "mild-impact sample", "share": (lambda h: h.value_counts().head(13).sum() / len(h))(
        keys.loc[keys["User"].isin(mild), "Hold"])},
])
print(top.round(3).to_string(index=False))
top.to_csv(data_dir / "top_hold_times.csv", index=False)

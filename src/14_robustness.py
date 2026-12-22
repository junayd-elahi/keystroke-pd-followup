from importlib import import_module
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import pairwise_distances, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from config import data_dir
features = import_module("03_features").features

TICK = 15.625
DRAWS = 6
win = pd.read_pickle(data_dir / "features_month.pkl").sort_index()
users = pd.read_pickle(data_dir / "users_clean.pkl").set_index("User")
keys = pd.read_pickle(data_dir / "keys_clean.pkl")
who = win.index.get_level_values("User")
people = who.unique()
label = (users.loc[people, "Parkinsons"] == "True").astype(int)
model = make_pipeline(StandardScaler(), RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1))


def record_wise(y, seed):
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    return cross_val_score(model, win, y, cv=cv, scoring="roc_auc").mean()


def first_last(months):
    return (months.groupby(level="User").head(1).droplevel("Month"),
            months.groupby(level="User").tail(1).droplevel("Month"))


def distances(first, last):
    scaler = StandardScaler().fit(first)
    return pairwise_distances(scaler.transform(last), scaler.transform(first))


def correct(d):
    return d.argmin(axis=1) == np.arange(len(d))


rng = np.random.default_rng(0)
rows = []
for seed in range(10):
    rows.append({"seed": seed, "labels": "reported", "auc": record_wise(label.loc[who].to_numpy(), seed)})
    for _ in range(4):
        fake = pd.Series(rng.permutation(label), index=people)
        rows.append({"seed": seed, "labels": "permuted", "auc": record_wise(fake.loc[who].to_numpy(), seed)})
splits = pd.DataFrame(rows)
print(splits.groupby("labels")["auc"].agg(["mean", "std", "min", "max", "count"]).round(3))
splits.to_csv(data_dir / "record_splits.csv", index=False)

keys["Month"] = keys["Date"].str[:4]
keys = keys[pd.MultiIndex.from_frame(keys[["User", "Month"]]).isin(win.index)]
first, last = first_last(win)
d = distances(first, last)
holds = {k: v.to_numpy() for k, v in keys.groupby(["User", "Month"])["Hold"]}


def timer_pattern(index):
    out = []
    for key in index:
        counts = np.histogram(np.mod(holds[key] + 0.5, TICK), bins=32, range=(0, TICK))[0]
        out.append(np.sqrt(counts / counts.sum()))
    return np.array(out)


def blurred_match(rng):
    blurred = keys.copy()
    for col in ["Hold", "Latency"]:
        blurred[col] += rng.uniform(-TICK / 2, TICK / 2, len(blurred))
    return correct(distances(*first_last(features(blurred, ["User", "Month"]).loc[win.index])))


t_first = timer_pattern(win.groupby(level="User").head(1).index)
t_last = timer_pattern(win.groupby(level="User").tail(1).index)
noise = np.random.default_rng(1)
blur = np.array([blurred_match(noise) for _ in range(DRAWS)])
timer = pd.DataFrame([("18 features", correct(d).sum(), len(d)),
                      ("timer pattern alone", correct(pairwise_distances(t_last, t_first)).sum(), len(d))]
                     + [(f"18 features, timer blurred (draw {i + 1})", m.sum(), len(d)) for i, m in enumerate(blur)]
                     + [("same accounts matched in every blurred draw", blur.all(axis=0).sum(), len(d))],
                     columns=["test", "matched", "of"])
print(timer.to_string(index=False))
timer.to_csv(data_dir / "timer_check.csv", index=False)

born = pd.to_numeric(users["BirthYear"], errors="coerce")
pd_status = (users["Parkinsons"] == "True").astype(int)
for name, ids in [("all", users.index), ("monthly", people)]:
    b, s = born.loc[ids], pd_status.loc[ids]
    known = b.notna()
    print(name, pd.DataFrame({"known": known.groupby(s).sum(), "median_birth_year": b.groupby(s).median()}))
    print(f"ROC-AUC of age alone {roc_auc_score(s[known], -b[known]):.3f} ({known.sum()} of {len(ids)} known)")

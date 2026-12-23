import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from config import data_dir

win = pd.read_pickle(data_dir / "features_month.pkl").sort_index()
users = pd.read_pickle(data_dir / "users_clean.pkl").set_index("User")
first = win.groupby(level="User").head(1).droplevel("Month")
last = win.groupby(level="User").tail(1).droplevel("Month")
model = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1)
conflict = users.index[(users["Parkinsons"] == "False") & (users["DiagnosisYear"] != "------")]


def matched_folds(y, frac, seed, same_class=True):
    ids = y.index
    rng = np.random.default_rng(seed)
    out = []
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(ids, y, ids):
        train_ids, test_ids = ids[tr], ids[te]
        if same_class:
            swaps, used = [], set()
            for t in rng.permutation(test_ids):
                d = rng.choice([d for d in train_ids if y[d] == y[t] and d not in used])
                used.add(d)
                swaps.append((d, t))
        else:
            swaps = list(zip(rng.permutation(train_ids), rng.permutation(test_ids)))
        X = first.loc[train_ids].copy()
        y_train = y.loc[train_ids].copy()
        for d, t in swaps[:round(frac * len(test_ids))]:
            X.loc[d] = first.loc[t]
            y_train.loc[d] = y[t]
        model.fit(X, y_train)
        out.append({"test": test_ids, "score": model.predict_proba(last.loc[test_ids])[:, 1],
                    "represented": {t for _, t in swaps[:round(frac * len(test_ids))]}})
    return out


def mean_auc(folds, y):
    return np.mean([roc_auc_score(y.loc[f["test"]], f["score"]) for f in folds])


def pairs(before, after, y, run):
    rows = []
    for fold, (b, a) in enumerate(zip(before, after)):
        test, label = b["test"], y.loc[b["test"]].to_numpy()
        case, control = np.nonzero(label == 1)[0], np.nonzero(label == 0)[0]
        weight = 1 / (len(case) * len(control))
        for i in case:
            for j in control:
                rows.append({"run": run, "fold": fold, "case": test[i], "control": test[j], "weight": weight,
                             "represented": (test[i] in a["represented"]) + (test[j] in a["represented"]),
                             "before": (np.sign(b["score"][i] - b["score"][j]) + 1) / 2,
                             "after": (np.sign(a["score"][i] - a["score"][j]) + 1) / 2})
    return rows


def summarise(p):
    p = p.assign(change=p["after"] - p["before"], w=p["weight"] / p["weight"].sum())
    groups = p.groupby("represented").apply(lambda g: pd.Series({
        "pairs": len(g), "improved": (g["change"] > 0).sum(), "worsened": (g["change"] < 0).sum(),
        "weight": g["w"].sum(), "before": np.average(g["before"], weights=g["w"]),
        "after": np.average(g["after"], weights=g["w"])}), include_groups=False)
    groups["change"] = groups["after"] - groups["before"]
    groups.index = groups.index.map({0: "neither", 1: "one", 2: "both"})
    contribution = groups["change"] * groups["weight"]
    gain = p["w"] @ p["change"]
    positive = p["change"].clip(lower=0) * p["w"]
    return groups, {"total_change": gain,
                    "net_share_new": contribution[["one", "both"]].sum() / gain,
                    "positive_share_new": positive[p["represented"] > 0].sum() / positive.sum()}


real = (users.loc[first.index, "Parkinsons"] == "True").astype(int)
labels = {"reported": lambda seed: real,
          "permuted": lambda seed: pd.Series(np.random.default_rng(100 + seed).permutation(real.to_numpy()), index=real.index)}

tables, shares, all_pairs = [], [], []
for name, label_for in labels.items():
    p = []
    for seed in range(10):
        y = label_for(seed)
        p += pairs(matched_folds(y, 0, seed), matched_folds(y, 0.5, seed), y, seed)
    p = pd.DataFrame(p).assign(labels=name)
    all_pairs.append(p)
    groups, share = summarise(p)
    tables.append(groups.assign(labels=name))
    by_run = [summarise(p[p["run"] == r])[1]["net_share_new"] for r in range(10)]
    leave_out = [summarise(p[p["run"] != r])[1]["net_share_new"] for r in range(10)]
    shares.append({"labels": name, **share, "distinct_account_pairs": len(p[["case", "control"]].drop_duplicates()),
                   "single_run_share_min": min(by_run), "single_run_share_max": max(by_run),
                   "leave_one_run_out_min": min(leave_out), "leave_one_run_out_max": max(leave_out),
                   "neither_single_run_min": min(summarise(p[p["run"] == r])[0].loc["neither", "change"] for r in range(10)),
                   "neither_single_run_max": max(summarise(p[p["run"] == r])[0].loc["neither", "change"] for r in range(10))})
table3 = pd.concat(tables)
print(table3.round(3).to_string())
print(pd.DataFrame(shares).round(3).T.to_string())
table3.to_csv(data_dir / "table3_pairs.csv")
pd.DataFrame(shares).to_csv(data_dir / "table3_shares.csv", index=False)
pd.concat(all_pairs).to_csv(data_dir / "table3_all_pairs.csv", index=False)

rows = []
for name, label_for in labels.items():
    for seed in range(10):
        y = label_for(seed)
        for frac in [0.5, 1]:
            rows.append({"check": "random replacement", "labels": name, "seed": seed, "exposed": frac,
                         "auc": mean_auc(matched_folds(y, frac, seed, same_class=False), y)})
kept = real.drop(conflict, errors="ignore")
for seed in range(10):
    for frac in [0, 0.5]:
        folds = matched_folds(kept, frac, seed)
        rows.append({"check": f"without conflicting controls ({len(kept)} accounts)", "labels": "reported", "seed": seed,
                     "exposed": frac, "auc": mean_auc(folds, kept), "represented": sum(len(f["represented"]) for f in folds)})
checks = pd.DataFrame(rows)
print(checks.groupby(["check", "labels", "exposed"])[["auc", "represented"]].mean().round(3))
random = checks[checks["check"] == "random replacement"].pivot_table("auc", ["labels", "seed"], "exposed")
zero = pd.read_csv(data_dir / "matched_dose.csv").set_index("seed")
for name, col in [("reported", "real"), ("permuted", "fake")]:
    r = random.loc[name]
    rises = ((r[0.5] > zero.loc[zero["exposed"] == 0, col]) & (r[1] > r[0.5])).sum()
    print(f"random replacement, {name}: rose at both steps in {rises} of 10 runs")
checks.to_csv(data_dir / "overlap_checks.csv", index=False)

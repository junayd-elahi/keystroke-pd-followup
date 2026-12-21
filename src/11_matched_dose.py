import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from config import data_dir

win = pd.read_pickle(data_dir / "features_month.pkl").sort_index()
users = pd.read_pickle(data_dir / "users_clean.pkl").set_index("User")
first = win.groupby(level="User").head(1).droplevel("Month")
last = win.groupby(level="User").tail(1).droplevel("Month")
ids = first.index
real = (users.loc[ids, "Parkinsons"] == "True").astype(int)

model = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1)

def matched_auc(y, frac, seed):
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

rows = []
for seed in range(10):
    fake = pd.Series(np.random.default_rng(100 + seed).permutation(real.to_numpy()), index=ids)
    for frac in [0, 0.25, 0.5, 1]:
        rows.append({"seed": seed, "exposed": frac,
                     "real": matched_auc(real, frac, seed), "fake": matched_auc(fake, frac, seed)})

res = pd.DataFrame(rows)
print(res.groupby("exposed")[["real", "fake"]].mean().round(3))
res.to_csv(data_dir / "matched_dose.csv", index=False)
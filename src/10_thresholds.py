import pandas as pd
from importlib import import_module
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from config import data_dir
features = import_module("03_features").features

users = pd.read_pickle(data_dir / "users.pkl").set_index("User")
keys = pd.read_pickle(data_dir / "keys.pkl")
keys = keys[keys["User"].isin(users.index)]
keys = keys[(keys["Hold"] > 0) & (keys["Hold"] <= 5000)
            & (keys["Latency"] > 0) & (keys["Latency"] <= 10000)
            & (keys["Flight"] > -5000) & (keys["Flight"] <= 10000)]
counts = keys["User"].value_counts()

model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=0)

rows = []
for t in [250, 500, 1000, 2000, 4000, 8000]:
    keep = counts[counts >= t].index
    feats = features(keys[keys["User"].isin(keep)], ["User"]).dropna()
    y = (users.loc[feats.index, "Parkinsons"] == "True").astype(int)
    scores = cross_val_score(model, feats, y, cv=cv, scoring="roc_auc").reshape(10, 5).mean(axis=1)
    for repeat, auc in enumerate(scores):
        rows.append({"min_keys": t, "n": len(y), "pd": y.sum(), "hc": len(y) - y.sum(), "repeat": repeat, "auc": auc})

res = pd.DataFrame(rows)
print(res.groupby(["min_keys", "n", "pd", "hc"])["auc"].agg(["mean", "min", "max"]).round(3))
res.to_csv(data_dir / "thresholds.csv", index=False)
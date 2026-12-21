import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from config import data_dir

win = pd.read_pickle(data_dir / "features_month.pkl")
users = pd.read_pickle(data_dir / "users_clean.pkl").set_index("User")
keys = pd.read_pickle(data_dir / "keys_clean.pkl")

# keystrokes recorded in each eligible person-month
counts = keys.groupby(["User", keys["Date"].str[:4]]).size()
counts.index.names = ["User", "Month"]
log_keys = np.log(counts.loc[win.index])

average = win.groupby(level="User").mean().add_suffix("_avg")
spread = win.groupby(level="User").std().add_suffix("_sd")
volume = log_keys.groupby(level="User").agg(["mean", "std"]).add_prefix("log_keys_")
y = (users.loc[spread.index, "Parkinsons"] == "True").astype(int)

inputs = {
    "spread": spread,
    "volume": volume,
    "volume + average": volume.join(average),
    "volume + average + spread": volume.join(average).join(spread),
}

model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=0)
rng = np.random.default_rng(0)

rows = []
for name, X in inputs.items():
    obs = cross_val_score(model, X, y, cv=cv, scoring="roc_auc").mean()
    null = np.array([cross_val_score(model, X, rng.permutation(y), cv=cv, scoring="roc_auc").mean()
                     for _ in range(200)])
    p = (1 + (null >= obs).sum()) / (len(null) + 1)
    rows.append({"inputs": name, "n_features": X.shape[1], "auc": obs, "null_mean": null.mean(), "p": p})
    print(f"{name:27s} AUC {obs:.3f}  shuffled mean {null.mean():.3f}  p = {p:.3f}")

print(f"People {len(y)} (PD {y.sum()}, HC {len(y) - y.sum()})")
pd.DataFrame(rows).to_csv(data_dir / "potential_solution.csv", index=False)

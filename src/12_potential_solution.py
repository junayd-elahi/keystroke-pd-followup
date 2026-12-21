import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from config import data_dir

win = pd.read_pickle(data_dir / "features_month.pkl")
users = pd.read_pickle(data_dir / "users_clean.pkl").set_index("User")

z = (win - win.mean()) / win.std()
counts = z.groupby(level="User").size()
drift = z.groupby(level="User").std()[counts >= 2]
y = (users.loc[drift.index, "Parkinsons"] == "True").astype(int)

model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=0)
obs = cross_val_score(model, drift, y, cv=cv, scoring="roc_auc").mean()

rng = np.random.default_rng(0)
null = np.array([cross_val_score(model, drift, rng.permutation(y), cv=cv, scoring="roc_auc").mean()
                 for _ in range(200)])
p = (1 + (null >= obs).sum()) / (len(null) + 1)
print(f"People {len(y)} (PD {y.sum()}, HC {len(y) - y.sum()})")
print(f"Drift AUC {obs:.3f}; shuffled mean {null.mean():.3f}, p = {p:.3f}")
pd.Series({"auc": obs, "null_mean": null.mean(), "p": p}).to_csv(data_dir / "potential_solution.csv")
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from config import data_dir

BOOTSTRAPS = 20000
feats = pd.read_pickle(data_dir / "features_person.pkl")
users = pd.read_pickle(data_dir / "users_clean.pkl").set_index("User")
y = (users.loc[feats.index, "Parkinsons"] == "True").astype(int)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=0)

prob = np.zeros(len(y))
for tr, te in cv.split(feats, y):
    prob[te] += model.fit(feats.iloc[tr], y.iloc[tr]).predict_proba(feats.iloc[te])[:, 1] / cv.n_repeats
pooled = roc_auc_score(y, prob)
rng = np.random.default_rng(0)
case, control = prob[y == 1], prob[y == 0]
boot = [roc_auc_score(np.r_[np.ones(len(case)), np.zeros(len(control))],
                      np.r_[rng.choice(case, len(case)), rng.choice(control, len(control))]) for _ in range(BOOTSTRAPS)]
low, high = np.percentile(boot, [2.5, 97.5])

conflict = users.index[(users["Parkinsons"] == "False") & (users["DiagnosisYear"] != "------")]
kept = ~feats.index.isin(conflict)
without = cross_val_score(model, feats[kept], y[kept], cv=cv, scoring="roc_auc").mean()

result = pd.DataFrame([
    {"analysis": "pooled held-out probabilities", "participants": len(y), "auc": pooled, "ci_low": low, "ci_high": high},
    {"analysis": "without conflicting controls", "participants": kept.sum(), "auc": without},
])
print(result.round(3).to_string(index=False))
result.to_csv(data_dir / "participant_checks.csv", index=False)

import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from config import data_dir

win = pd.read_pickle(data_dir / "features_month.pkl")
users = pd.read_pickle(data_dir / "users_clean.pkl").set_index("User")
people = win.index.get_level_values("User").to_numpy()
X = win.to_numpy()
real = (users.loc[people, "Parkinsons"] == "True").astype(int).to_numpy()

model = make_pipeline(StandardScaler(), RandomForestClassifier(n_estimators=300, random_state=0))

def ladder_auc(y, frac, seed):
    rng = np.random.default_rng(seed)
    aucs = []
    for train, test in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, people):
        test_idx, leak_idx = [], []
        for p in np.unique(people[test]):
            idx = rng.permutation(test[people[test] == p])
            test_idx.append(idx[0])
            k = round(frac * (len(idx) - 1))
            leak_idx.extend(idx[1:1 + k])
        train = np.concatenate([train, leak_idx]).astype(int)
        model.fit(X[train], y[train])
        aucs.append(roc_auc_score(y[test_idx], model.predict_proba(X[test_idx])[:, 1]))
    return np.mean(aucs)

results = []
for frac in [0, 0.25, 0.5, 1.0]:
    for seed in range(5):
        tag = pd.Series(np.random.default_rng(100 + seed).integers(0, 2, len(np.unique(people))),
                        index=np.unique(people))
        fake = tag.loc[people].to_numpy()
        results.append({"leak": frac, "seed": seed,
                        "real": ladder_auc(real, frac, seed), "fake": ladder_auc(fake, frac, seed)})

results = pd.DataFrame(results)
print(results.groupby("leak")[["real", "fake"]].mean().round(2))
results.to_csv(data_dir / "ladder.csv", index=False)
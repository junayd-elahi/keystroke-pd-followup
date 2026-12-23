import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from config import data_dir

win = pd.read_pickle(data_dir / "features_month.pkl")
feats = pd.read_pickle(data_dir / "features_person.pkl")
users = pd.read_pickle(data_dir / "users_clean.pkl").set_index("User")
keys = pd.read_pickle(data_dir / "keys_clean.pkl")
monthly = win.index.get_level_values("User")

users["n_keys"] = keys["User"].value_counts()
users["born"] = pd.to_numeric(users["BirthYear"], errors="coerce")
rows = []
for cohort, people in [("full", users.index), ("monthly", monthly.unique())]:
    for group, g in users.loc[people].groupby(users["Parkinsons"].loc[people].map({"True": "PD", "False": "control"})):
        rows.append({"cohort": cohort, "group": group, "n": len(g), "birth_year_known": g["born"].notna().sum(),
                     "median_birth_year": g["born"].median(), "levodopa": (g["Levadopa"] == "True").sum(),
                     "median_retained_keystrokes": g["n_keys"].median()})
table8 = pd.DataFrame(rows)
print(table8.to_string(index=False))
print("impact entries, full PD group:", users.loc[users["Parkinsons"] == "True", "Impact"].value_counts().to_dict())
table8.to_csv(data_dir / "cohorts.csv", index=False)

lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
rf = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1)
models = {"logistic regression": lr, "random forest": rf}
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=0)
y = (users.loc[feats.index, "Parkinsons"] == "True").astype(int)
rows = []
for name, mask in [("one record per participant, n = 131", np.ones(len(feats), bool)),
                   ("one record per participant, n = 98", feats.index.isin(monthly))]:
    rows.append({"analysis": name, **{m: cross_val_score(model, feats[mask], y[mask], cv=cv, scoring="roc_auc").mean()
                                      for m, model in models.items()}})

who = monthly.to_numpy()
y_month = (users.loc[who, "Parkinsons"] == "True").astype(int).to_numpy()
weight = 1 / pd.Series(who).map(pd.Series(who).value_counts()).to_numpy()
monthly_rows = {k: {} for k in ["monthly records", "monthly records, equal weight per participant",
                                "monthly records, one mean score per participant"]}
for m, model in models.items():
    scaled = make_pipeline(StandardScaler(), model) if m == "random forest" else model
    plain, weighted, averaged = [], [], []
    for seed in range(10):
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(win, y_month, who):
            p = scaled.fit(win.iloc[tr], y_month[tr]).predict_proba(win.iloc[te])[:, 1]
            plain.append(roc_auc_score(y_month[te], p))
            weighted.append(roc_auc_score(y_month[te], p, sample_weight=weight[te]))
            mean_p = pd.Series(p).groupby(who[te]).mean()
            averaged.append(roc_auc_score(pd.Series(y_month[te]).groupby(who[te]).first(), mean_p))
    for k, v in zip(monthly_rows, [plain, weighted, averaged]):
        monthly_rows[k][m] = np.mean(v)
rows += [{"analysis": k, **v} for k, v in monthly_rows.items()]
table9 = pd.DataFrame(rows)
print(table9.round(3).to_string(index=False))
table9.to_csv(data_dir / "model_sensitivity.csv", index=False)

t10 = pd.read_csv(data_dir / "potential_solution.csv")
p = t10["p"].to_numpy()
order = np.argsort(p)
holm = np.maximum.accumulate(np.minimum(1, p[order] * (len(p) - np.arange(len(p)))))
t10.loc[t10.index[order], "holm_p"] = holm
print(t10.round(3).to_string(index=False))
t10.to_csv(data_dir / "potential_solution_holm.csv", index=False)

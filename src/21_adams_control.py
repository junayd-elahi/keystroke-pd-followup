import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from config import data_dir

PERMS = 200
users_all = pd.read_pickle(data_dir / "users.pkl")
linked = users_all[users_all["User"].isin(pd.read_pickle(data_dir / "keys.pkl")["User"].unique())]
users = pd.read_pickle(data_dir / "users_clean.pkl").set_index("User")
keys = pd.read_pickle(data_dir / "keys_clean.pkl")
print("impact entries, 162 linked PD accounts:",
      linked.loc[linked["Parkinsons"] == "True", "Impact"].value_counts().to_dict())


def kurt(s):
    return s.kurt()


def adams_features(keys):
    stats = ["mean", "std", "skew", kurt]
    hold = keys[keys["Hand"].isin(["L", "R"])].groupby(["User", "Hand"])["Hold"].agg(stats).unstack()
    lat = keys[keys["Direction"].isin(["LL", "LR", "RL", "RR"])].groupby(["User", "Direction"])["Latency"] \
        .agg(stats).unstack()
    hold.columns = [f"hold_{h}_{s}" for s, h in hold.columns]
    lat.columns = [f"lat_{d}_{s}" for s, d in lat.columns]
    hold["hold_L_minus_R"] = hold["hold_L_mean"] - hold["hold_R_mean"]
    lat["lat_LR_minus_RL"] = lat["lat_LR_mean"] - lat["lat_RL_mean"]
    lat["lat_LL_minus_RR"] = lat["lat_LL_mean"] - lat["lat_RR_mean"]
    return hold, lat


def fold_auc(hold, lat, y, fit_on_all):
    aucs = []
    for tr, te in StratifiedKFold(10, shuffle=True, random_state=0).split(hold, y):
        fit = slice(None) if fit_on_all else tr
        scores = np.column_stack([LinearDiscriminantAnalysis().fit(x[fit], y[fit]).transform(x)[:, 0]
                                  for x in (hold, lat)])
        model = make_pipeline(StandardScaler(), LogisticRegression()).fit(scores[tr], y[tr])
        aucs.append(roc_auc_score(y[te], model.predict_proba(scores[te])[:, 1]))
    return np.mean(aucs)


no_levodopa = users["Levadopa"] == "False"
control = users["Parkinsons"] == "False"
mild = (users["Parkinsons"] == "True") & (users["Impact"] == "Mild")
blank = (users["Parkinsons"] == "True") & (users["Impact"] == "")
hold_all, lat_all = adams_features(keys)
rng = np.random.default_rng(0)
rows = []
for rule, keep in [("mild only", no_levodopa & (control | mild)), ("include blank", no_levodopa & (control | mild | blank))]:
    ids = users.index[keep].sort_values()
    hold, lat = hold_all.loc[ids].to_numpy(), lat_all.loc[ids].to_numpy()
    y = (users.loc[ids, "Parkinsons"] == "True").astype(int).to_numpy()
    perms = [rng.permutation(y) for _ in range(PERMS)]
    for fit_on_all in [False, True]:
        rows.append({"rule": rule, "pd": y.sum(), "controls": len(y) - y.sum(),
                     "lda_fitted_on": "all labels (invalid)" if fit_on_all else "training folds",
                     "reported": fold_auc(hold, lat, y, fit_on_all),
                     "permuted": [fold_auc(hold, lat, p, fit_on_all) for p in perms]})
table6 = pd.DataFrame(rows)
for rule, g in table6.groupby("rule", sort=False):
    valid, invalid = np.array(g["permuted"].iloc[0]), np.array(g["permuted"].iloc[1])
    print(f"{rule}: all-label fitting higher in {(invalid > valid).sum()} of {PERMS} permutations")
table6["permuted"] = table6["permuted"].map(np.mean)
print(table6.round(4).to_string(index=False))
table6.to_csv(data_dir / "adams_control.csv", index=False)

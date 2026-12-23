import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from config import data_dir

win = pd.read_pickle(data_dir / "features_month.pkl").sort_index()
users = pd.read_pickle(data_dir / "users_clean.pkl").set_index("User")
who = win.index.get_level_values("User").to_numpy()
month = win.index.get_level_values("Month").to_numpy()
people = pd.unique(who)
real = (users.loc[who, "Parkinsons"] == "True").astype(int).to_numpy()
splits = pd.read_csv(data_dir / "record_splits.csv")


def record_folds(y, seed):
    return StratifiedKFold(5, shuffle=True, random_state=seed).split(win, y)


def subject_folds(y, seed):
    return StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(win, y, who)


def copy_label(y, folds):
    aucs, same = [], np.zeros(len(win), bool)
    for tr, te in folds:
        scaler = StandardScaler().fit(win.iloc[tr])
        nearest = tr[pairwise_distances(scaler.transform(win.iloc[te]), scaler.transform(win.iloc[tr])).argmin(1)]
        aucs.append(roc_auc_score(y[te], y[nearest]))
        same[te] = who[nearest] == who[te]
    return np.mean(aucs), same


auc_record, same = copy_label(real, record_folds(real, 0))
auc_subject = np.mean([copy_label(real, subject_folds(real, s))[0] for s in range(10)])
rng = np.random.default_rng(0)
coin = [pd.Series(rng.integers(0, 2, len(people)), index=people).loc[who].to_numpy() for _ in range(20)]
copy = pd.DataFrame([
    ("reported", "record-wise, first seed", auc_record),
    ("reported", "subject-wise, mean of ten seeds", auc_subject),
    ("equal probability", "record-wise, first seed", np.mean([copy_label(y, record_folds(y, 0))[0] for y in coin])),
    ("equal probability", "subject-wise, first seed", np.mean([copy_label(y, subject_folds(y, 0))[0] for y in coin])),
], columns=["labels", "split", "auc"])
print(copy.round(3).to_string(index=False))
print(f"closest training month from the same account: {same.sum()} of {len(win)}")
copy.to_csv(data_dir / "copy_label.csv", index=False)

rows, pairs = [], []
for seed in range(10):
    for fold, (tr, te) in enumerate(record_folds(real, seed)):
        in_train = set(who[tr])
        absent = np.array([u not in in_train for u in who[te]])
        case, control = te[real[te] == 1], te[real[te] == 0]
        both = np.outer(absent[real[te] == 1], absent[real[te] == 0])
        rows.append({"seed": seed, "fold": fold, "pairs": both.size, "both_absent": both.sum(),
                     "test_records": len(te), "seen_in_training": (~absent).sum(),
                     "later_month_in_training": sum((month[tr][who[tr] == who[i]] > month[i]).any() for i in te)})
        if seed == 0:
            a, b = np.nonzero(both)
            pairs += list(zip(who[case[a]], who[control[b]]))
folds = pd.DataFrame(rows)
folds["weight"] = folds["both_absent"] / folds["pairs"] / len(folds)
runs = folds.groupby("seed")["both_absent"].sum()
first = folds[folds["seed"] == 0].drop(columns="weight").sum()
print(f"pairs with both accounts absent: {folds['both_absent'].sum()} of {folds['pairs'].sum()}, "
      f"{100 * folds['weight'].sum():.2f}% of the ROC-AUC weight")
print(f"folds with none: {(folds['both_absent'] == 0).sum()} of {len(folds)}; runs with none: "
      f"{list(runs[runs == 0].index)}, ROC-AUC {splits.query('labels == \"reported\"').set_index('seed').loc[runs[runs == 0].index, 'auc'].round(3).tolist()}")
print(f"first seed: {first['seen_in_training']} of {first['test_records']} test records seen in training, "
      f"{first['both_absent']} of {first['pairs']} pairs both absent "
      f"({len({a for a, _ in pairs})} PD and {len({b for _, b in pairs})} control accounts, {len(set(pairs))} account pairs), "
      f"{first['later_month_in_training']} with a later month in training")
folds.to_csv(data_dir / "record_pairs.csv", index=False)

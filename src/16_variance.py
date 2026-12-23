import numpy as np
import pandas as pd
from config import data_dir

PERMS = 19999
win = pd.read_pickle(data_dir / "features_month.pkl")
users = pd.read_pickle(data_dir / "users_clean.pkl").set_index("User")
who = win.index.get_level_values("User")
people = who.unique()
person = people.get_indexer(who)
label = (users.loc[people, "Parkinsons"] == "True").to_numpy().astype(float)
x = win.to_numpy()


def shares(labels, weight):
    n = np.bincount(person, weight)
    s = np.array([np.bincount(person, weight * x[:, j]) for j in range(x.shape[1])]).T 
    grand = s.sum(0) / n.sum()
    total = (weight[:, None] * (x - grand) ** 2).sum(0)
    month = (weight[:, None] * (x - (s / n[:, None])[person]) ** 2).sum(0)
    status = 0
    for g in [labels, 1 - labels]:
        n_g = g @ n
        status = status + n_g[:, None] * ((g @ s) / n_g[:, None] - grand) ** 2
    return status / total, (total - month - status) / total, month / total


rng = np.random.default_rng(0)
perms = np.array([rng.permutation(label) for _ in range(PERMS)])
rows = []
for name, weight in [("each record", np.ones(len(win))),
                     ("each participant", 1 / np.bincount(person)[person])]:
    status, between, within = shares(label[None], weight)
    null = shares(perms, weight)[0]
    rows.append({"weighting": name,
                 "status": status.mean(),
                 "between_participants": between.mean(),
                 "within_participant": within.mean(),
                 "status_permuted_mean": null.mean(),
                 "p": (1 + (null.mean(1) >= status.mean()).sum()) / (PERMS + 1),
                 "smallest_feature_p": ((1 + (null >= status).sum(0)) / (PERMS + 1)).min()})
result = pd.DataFrame(rows)
print(result.round(3).to_string(index=False))
result.to_csv(data_dir / "variance.csv", index=False)

import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, cross_val_score
from config import data_dir

win = pd.read_pickle(data_dir / "features_month.pkl")
users = pd.read_pickle(data_dir / "users_clean.pkl").set_index("User")
people = win.index.get_level_values("User")
real = (users.loc[people, "Parkinsons"] == "True").astype(int).to_numpy()

model = make_pipeline(StandardScaler(), RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=1))

def auc(y, cv):
    groups = people if isinstance(cv, StratifiedGroupKFold) else None
    return cross_val_score(model, win, y, groups=groups, cv=cv, scoring="roc_auc", n_jobs=1).mean()

def grouped_mean(y):
    return np.mean([auc(y, StratifiedGroupKFold(5, shuffle=True, random_state=s)) for s in range(10)])

rows = StratifiedKFold(5, shuffle=True, random_state=0)
persons = StratifiedGroupKFold(5, shuffle=True, random_state=0)
rng = np.random.default_rng(0)

print(f"Real labels  row-wise {auc(real, rows):.2f}  person-wise {auc(real, persons):.2f}")
pw = [auc(real, StratifiedGroupKFold(5, shuffle=True, random_state=s)) for s in range(10)]
print(f"Real person-wise over 10 splits: mean {np.mean(pw):.2f}, range {min(pw):.2f}-{max(pw):.2f}")

fake_rows, fake_persons = [], []
for _ in range(20):
    tag = pd.Series(rng.integers(0, 2, people.nunique()), index=people.unique())
    fake = tag.loc[people].to_numpy()
    fake_rows.append(auc(fake, rows))
    fake_persons.append(auc(fake, persons))
print(f"Fake labels  row-wise {np.mean(fake_rows):.2f}  person-wise {np.mean(fake_persons):.2f}")

obs = np.mean(pw)
person_label = pd.Series(real, index=people).groupby(level=0).first()
null = []
for i in range(100):
    shuffled = pd.Series(rng.permutation(person_label.to_numpy()), index=person_label.index)
    null.append(grouped_mean(shuffled.loc[people].to_numpy()))
    print(i, round(null[-1], 3))
null = np.array(null)
p_low = (1 + (null <= obs).sum()) / (len(null) + 1)
print(f"Real person-wise {obs:.3f}; shuffled mean {null.mean():.3f}, "
      f"95% range {np.percentile(null, 2.5):.3f}-{np.percentile(null, 97.5):.3f}, p(low) = {p_low:.3f}")
pd.Series(null, name="null_auc").to_csv(data_dir / "grouped_null.csv", index=False)
pd.DataFrame({"split": ["row-wise", "person-wise"],
              "real": [auc(real, rows), obs],
              "fake": [np.mean(fake_rows), np.mean(fake_persons)]}
             ).to_csv(data_dir / "leakage_bars.csv", index=False)
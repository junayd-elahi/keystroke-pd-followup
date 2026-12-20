import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import pairwise_distances
from config import data_dir

win = pd.read_pickle(data_dir / "features_month.pkl")
users = win.index.get_level_values("User").to_numpy()

X = StandardScaler().fit_transform(win)
d = pairwise_distances(X)
np.fill_diagonal(d, np.inf)
nearest = d.argmin(axis=1)

acc = (users[nearest] == users).mean()
n = pd.Series(users).map(pd.Series(users).value_counts())
chance = ((n - 1) / (len(users) - 1)).mean()
print(f"Re-identification accuracy {acc:.2f} vs chance {chance:.3f}")
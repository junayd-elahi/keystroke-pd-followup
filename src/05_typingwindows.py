import pandas as pd
from config import data_dir
from importlib import import_module
features = import_module("03_features").features

keys = pd.read_pickle(data_dir / "keys_clean.pkl")
keys["Month"] = keys["Date"].str[:4]

n = keys.groupby(["User", "Month"]).size()
good = n[n >= 500].index
keys = keys.set_index(["User", "Month"]).loc[good].reset_index()

win = features(keys, ["User", "Month"]).dropna()
months = win.groupby(level="User").size()
win = win[win.index.get_level_values("User").isin(months[months >= 2].index)]

print(win.shape, "person-months")
print(win.index.get_level_values("User").nunique(), "people with 2+ months")
win.to_pickle(data_dir / "features_month.pkl")
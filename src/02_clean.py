import pandas as pd
from config import *

users = pd.read_pickle(data_dir / "users.pkl")
keys = pd.read_pickle(data_dir / "keys.pkl")

keys = keys[keys["User"].isin(users["User"])]
keys = keys[(keys["Hold"] > 0) & (keys["Hold"] <= 5000)
            & (keys["Latency"] > 0) & (keys["Latency"] <= 10000)
            & (keys["Flight"] > -5000) & (keys["Flight"] <= 10000)]

counts = keys["User"].value_counts()
keep = counts[counts >= 2000].index
keys = keys[keys["User"].isin(keep)]
users = users[users["User"].isin(keep)]

print(len(users), "participants")
print(users["Parkinsons"].value_counts())
print(len(keys), "clean keystrokes")

users.to_pickle(data_dir / "users_clean.pkl")
keys.to_pickle(data_dir / "keys_clean.pkl")
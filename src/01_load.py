import pandas as pd
from pathlib import Path
from config import *

def read_user(path):
    row = {"User": path.stem.replace("User_", "")}
    for line in path.read_text().splitlines():
        if ":" in line:
            key ,value = line.split(":", 1)
            row[key.strip()] = value.strip()
    return row

users = pd.DataFrame([read_user(p) for p in sorted(user_dir.glob("*.txt"))])
print(users.shape)
print(users["Parkinsons"].value_counts())

cols = ["User", "Date", "Time", "Hand", "Hold", "Direction", "Latency", "Flight"]

def read_keys(path):
    df = pd.read_csv(path, sep="\t", header=None, names=cols, usecols=range(8), on_bad_lines="skip",dtype=str)
    for c in ["Hold","Latency","Flight"]:
        df[c] = pd.to_numeric(df[c],errors="coerce")
    return df

keys = pd.concat([read_keys(p) for p in sorted(keys_dir.glob("*.txt"))],ignore_index=True)
print(keys.shape)
print(keys["User"].nunique(), "users with keystrokes")
print(keys[["Hold", "Latency", "Flight"]].describe())


out = Path(data_dir)
out.mkdir(exist_ok=True)
users.to_pickle(out / "users.pkl")
keys.to_pickle(out / "keys.pkl")
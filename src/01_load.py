import pandas as pd
from src.config import user_dir

def read_user(path):
    row = {"User": path.stem.replace("User_", "")}
    for line in path.read_text().splitlines():
        if ":" in line:
            key ,value = line.split(":", 1)
            row[key.strip()] = value.strip()
    return row

users = pd.DataFrame([read_user(p) for p in user_dir.glob("*.txt")])
print(users.shape)
print(users["Parkinsons"].value_counts())
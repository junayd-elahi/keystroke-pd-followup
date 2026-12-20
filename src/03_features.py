import pandas as pd
from config import data_dir

def features(keys, by):
    stats = ["mean", "std", "median"]
    hold = (keys[keys["Hand"].isin(["L", "R"])]
            .groupby(by + ["Hand"])["Hold"].agg(stats).unstack("Hand"))
    lat = (keys[keys["Direction"].isin(["LL", "LR", "RL", "RR"])]
           .groupby(by + ["Direction"])["Latency"].agg(stats).unstack("Direction"))
    hold.columns = [f"hold_{h}_{s}" for s, h in hold.columns]
    lat.columns = [f"lat_{d}_{s}" for s, d in lat.columns]
    return hold.join(lat)

if __name__ == "__main__":
    keys = pd.read_pickle(data_dir / "keys_clean.pkl")
    feats = features(keys, ["User"])
    print(feats.shape)
    print(feats.isna().sum().sum(), "missing values")
    feats.to_pickle(data_dir / "features_person.pkl")
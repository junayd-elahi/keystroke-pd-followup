import pandas as pd
from config import data_dir

win = pd.read_pickle(data_dir / "features_month.pkl")

def icc1(x, groups):
    g = x.groupby(groups)
    n, means = g.size(), g.mean()
    N, k = len(x), len(n)
    msb = (n * (means - x.mean()) ** 2).sum() / (k - 1)
    msw = ((x - g.transform("mean")) ** 2).sum() / (N - k)
    n0 = (N - (n ** 2).sum() / N) / (k - 1)
    return (msb - msw) / (msb + (n0 - 1) * msw)

users = win.index.get_level_values("User")
icc = win.apply(lambda col: icc1(col, users)).sort_values()
print(icc.round(2))
print("median ICC", round(icc.median(), 2))
icc.to_csv(data_dir / "icc.csv")
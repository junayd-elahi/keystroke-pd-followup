import pandas as pd
from config import data_dir

users = pd.read_pickle(data_dir / "users.pkl")
keys = pd.read_pickle(data_dir / "keys.pkl")
keys_clean = pd.read_pickle(data_dir / "keys_clean.pkl")
win = pd.read_pickle(data_dir / "features_month.pkl")
status = users.set_index("User")["Parkinsons"]


def row(step, who):
    s = pd.Series(who).map(status)
    return {"step": step, "n": len(s), "pd": int((s == "True").sum()), "controls": int((s == "False").sum())}


linked = keys[keys["User"].isin(users["User"])]
timed = linked[(linked["Hold"] > 0) & (linked["Hold"] <= 5000)
               & (linked["Latency"] > 0) & (linked["Latency"] <= 10000)
               & (linked["Flight"] > -5000) & (linked["Flight"] <= 10000)]
participants = keys_clean["User"].unique()

keys_clean["Month"] = keys_clean["Date"].str[:4]
n = keys_clean.groupby(["User", "Month"]).size()
eligible = n[n >= 500].index.get_level_values("User")
monthly = win.index.get_level_values("User")

conflict = users.loc[(users["Parkinsons"] == "False") & (users["DiagnosisYear"] != "------"), "User"]

flow = pd.DataFrame([
    row("user records", users["User"]),
    row("user records with keystrokes", users["User"][users["User"].isin(keys["User"])]),
    row("parsed keystroke events", keys["User"]),
    row("events linked to a user record", linked["User"]),
    row("events after timing filters", timed["User"]),
    row("events from accounts with 2,000+ keystrokes", keys_clean["User"]),
    row("extra copies of identical rows", keys_clean.loc[keys_clean.drop(columns="Month").duplicated(), "User"]),
    row("participant-level cohort", participants),
    row("months with 500+ keystrokes", eligible),
    row("monthly cohort months", monthly),
    row("monthly cohort", monthly.unique()),
    row("controls with a diagnosis year", conflict),
    row("of those, in the monthly cohort", conflict[conflict.isin(monthly)]),
])
print(flow.to_string(index=False))
flow.to_csv(data_dir / "cohort_flow.csv", index=False)

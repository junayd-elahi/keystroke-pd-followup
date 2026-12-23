import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, permutation_test_score
from config import data_dir

feats = pd.read_pickle(data_dir / "features_person.pkl")
users = pd.read_pickle(data_dir / "users_clean.pkl").set_index("User")
y = (users.loc[feats.index, "Parkinsons"] == "True").astype(int)

model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=0)

auc, perm_aucs, p = permutation_test_score(
    model, feats, y, cv=cv, scoring="roc_auc", n_permutations=200, random_state=0)
print(f"Participant-level AUC {auc:.3f}, shuffled-label mean {perm_aucs.mean():.3f}, p = {p:.3f}")
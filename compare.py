import time
import pandas as pd
from urllib.parse import urlparse
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from features import extract_features

df = pd.read_csv("dataset/dataset.csv")
df = df.drop_duplicates(subset="URL").reset_index(drop=True)
X = pd.DataFrame(df["URL"].apply(extract_features).tolist()).drop(columns=["is_https"])
y = df["label"]
groups = df["URL"].apply(lambda u: (urlparse(u).hostname or "").replace("www.", ""))

tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(X, y, groups))
X_tr, X_te, y_tr, y_te = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
sc = StandardScaler().fit(X_tr)
X_tr_s, X_te_s = sc.transform(X_tr), sc.transform(X_te)

models = [
    ("Régression logistique", LogisticRegression(max_iter=1000), True),
    ("Arbre de décision", DecisionTreeClassifier(min_samples_leaf=5, random_state=42), False),
    ("Random Forest", RandomForestClassifier(n_estimators=100, min_samples_leaf=5, random_state=42, n_jobs=-1), False),
    ("KNN (k=5)", KNeighborsClassifier(n_neighbors=5, n_jobs=-1), True),
]

rows = []
for name, m, scaled in models:
    a, b = (X_tr_s, X_te_s) if scaled else (X_tr, X_te)
    t0 = time.time()
    m.fit(a, y_tr)
    dt = time.time() - t0
    p = m.predict(b)
    rows.append({
        "Modèle": name,
        "Accuracy": accuracy_score(y_te, p),
        "Précision (phishing)": precision_score(y_te, p, pos_label=0),
        "Rappel (phishing)": recall_score(y_te, p, pos_label=0),
        "F1 (phishing)": f1_score(y_te, p, pos_label=0),
        "Temps (s)": round(dt, 1),
    })
    print(rows[-1])

# --- SVM (entraîné sur un échantillon de 20 000 lignes) ---
import numpy as np
from sklearn.svm import SVC

rng = np.random.RandomState(42)
idx = rng.choice(len(X_tr_s), 20000, replace=False)

for kernel in ["linear", "rbf"]:
    m = SVC(kernel=kernel)
    t0 = time.time()
    m.fit(X_tr_s[idx], y_tr.iloc[idx])
    dt = time.time() - t0
    p = m.predict(X_te_s)
    rows.append({
        "Modèle": f"SVM {kernel} (20k)",
        "Accuracy": accuracy_score(y_te, p),
        "Précision (phishing)": precision_score(y_te, p, pos_label=0),
        "Rappel (phishing)": recall_score(y_te, p, pos_label=0),
        "F1 (phishing)": f1_score(y_te, p, pos_label=0),
        "Temps (s)": round(dt, 1),
    })
    print(rows[-1])

res = pd.DataFrame(rows).round(4).sort_values("F1 (phishing)", ascending=False)
res.to_csv("results.csv", index=False)
print(res)
print("results.csv mis à jour.")
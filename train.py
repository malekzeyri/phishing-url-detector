import joblib
import pandas as pd
from urllib.parse import urlparse
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from features import extract_features

df = pd.read_csv("dataset/dataset.csv")
df = df.drop_duplicates(subset="URL").reset_index(drop=True)

X = pd.DataFrame(df["URL"].apply(extract_features).tolist())
X = X.drop(columns=["is_https"])      # trop lié à la construction du dataset
y = df["label"]
groups = df["URL"].apply(lambda u: (urlparse(u).hostname or "").replace("www.", ""))

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(X, y, groups))
X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

scaler = StandardScaler().fit(X_train)

rf = RandomForestClassifier(n_estimators=100, min_samples_leaf=5,
                            random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)

print(classification_report(y_test, rf.predict(X_test),
                            target_names=["Phishing", "Légitime"]))

imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
print(imp.head(10))

joblib.dump(rf, "model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(list(X.columns), "columns.pkl")
print("Fichiers sauvegardés.")
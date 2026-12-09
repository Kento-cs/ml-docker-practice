import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
import joblib

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

def add_features(df):
    df = df.copy()
    # 敬称を取り出す（"Braund, Mr. Owen" → "Mr"）
    df["Title"] = df["Name"].str.extract(r",\s*([^\.]+)\.")[0]
    df["Title"] = df["Title"].replace(
        {"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"}
    )
    rare = ~df["Title"].isin(["Mr", "Mrs", "Miss", "Master"])
    df.loc[rare, "Title"] = "Rare"
    # 家族の人数
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
    return df

train = add_features(train)
test = add_features(test)

num_cols = ["Age", "Fare", "SibSp", "Parch", "Pclass", "FamilySize", "IsAlone"]
cat_cols = ["Sex", "Embarked", "Title"]

preprocess = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), num_cols),
    ("cat", Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("oh", OneHotEncoder(handle_unknown="ignore")),
    ]), cat_cols),
])

model = Pipeline([
    ("prep", preprocess),
    ("clf", RandomForestClassifier(
        n_estimators=300,
        max_depth=5,
        min_samples_leaf=2,
        random_state=42,
    )),
])

X, y = train[num_cols + cat_cols], train["Survived"]
print("CV accuracy:", cross_val_score(model, X, y, cv=5).mean())  # → 0.8305 が出ればOK

model.fit(X, y)
joblib.dump(model, "data/model.joblib")

pd.DataFrame({
    "PassengerId": test["PassengerId"],
    "Survived": model.predict(test[num_cols + cat_cols]),
}).to_csv("data/submission.csv", index=False)

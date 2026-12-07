
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import *

# 1. Load dataset
df = pd.read_csv("set2_employee_attrition.csv")

df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

print("Dataset Shape:", df.shape)
mlflow.set_experiment("Employee_Attrition_Prediction")
# 2. Remove duplicates
df = df.drop_duplicates()

# 3. EDA Graphs
sns.countplot(data=df, x="attrition")
plt.title("Attrition Distribution")
plt.savefig("attrition.png")
plt.savefig("graph.png")
plt.close()

sns.boxplot(data=df, x="attrition", y="age")
plt.title("Age vs Attrition")
plt.savefig("age_attrition.png")
plt.savefig("graph.png")
plt.close()
# 4. Separate features and target
X = df.drop("attrition", axis=1)

y = df["attrition"].astype(str).str.strip().str.lower().map(
    {"yes": 1, "no": 0}
)

if y.isnull().any():
    raise ValueError("Check attrition values. Expected Yes/No.")

# 5. Preprocessing
num = X.select_dtypes(include="number").columns
cat = X.select_dtypes(exclude="number").columns

preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", StandardScaler())
    ]), num),

    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore"))
    ]), cat)
])

# 6. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2,
    random_state=42, stratify=y
)

# 7. Train two models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(random_state=42)
}

best_f1 = -1


mlflow.set_experiment("Employee_Attrition_Prediction")

best_f1 = -1

for name, classifier in models.items():

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    with mlflow.start_run(run_name=name):

        model.fit(X_train, y_train)
        pred = model.predict(X_test)

        acc = accuracy_score(y_test, pred)
        prec = precision_score(y_test, pred, zero_division=0)
        rec = recall_score(y_test, pred, zero_division=0)
        f1 = f1_score(y_test, pred, zero_division=0)

        print("\nModel:", name)
        print("Accuracy:", acc)
        print("Precision:", prec)
        print("Recall:", rec)
        print("F1 Score:", f1)

        cm = confusion_matrix(y_test, pred)
        print("Confusion Matrix:\n", cm)

        # Log parameters
        mlflow.log_param("model_name", name)

        # Log metrics
        mlflow.log_metrics({
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1
        })

        # Save model artifact
        mlflow.sklearn.log_model(model, artifact_path="model")

        if f1 > best_f1:
            best_f1 = f1
            best_model = model

# Save best model
joblib.dump({
    "model": best_model,
    "features": X.columns.tolist()
}, "best_model.joblib")

print("\nMLflow Tracking Completed!")
print("Best Model F1 Score:", best_f1)

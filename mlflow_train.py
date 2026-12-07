
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# 1. Load Dataset
df = pd.read_csv("set2_employee_attrition.csv")

df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

print("Dataset Shape:", df.shape)

# 2. Remove duplicates
df = df.drop_duplicates()

# 3. Separate features and target
X = df.drop("attrition", axis=1)

y = df["attrition"].astype(str).str.strip().str.lower().map(
    {"yes": 1, "no": 0}
)

if y.isnull().any():
    raise ValueError("Attrition must contain only Yes/No values")

# 4. Preprocessing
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

# 5. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 6. Define Models
models = {
    "Logistic Regression": LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
),
    "Random Forest": RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
    )
}

# 7. MLflow Experiment
mlflow.set_experiment("Employee_Attrition_Prediction")

best_f1 = -1
best_model = None
best_name = None

# 8. Train and Track Models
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

        print("Confusion Matrix:")
        print(confusion_matrix(y_test, pred))

        # Log parameters
        mlflow.log_param("model_name", name)

        # Log metrics
        mlflow.log_metrics({
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1
        })

        # Save model using CloudPickle
        mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            serialization_format="cloudpickle"
        )

        # Select best model
        if f1 > best_f1:
            best_f1 = f1
            best_model = model
            best_name = name

# 9. Save Best Model
import joblib

joblib.dump({
    "model": best_model,
    "features": X.columns.tolist()
}, "best_model.joblib")

print("\nMLflow Tracking Completed!")
print("Best Model:", best_name)
print("Best F1 Score:", best_f1)
print("Best Model Saved Successfully!")

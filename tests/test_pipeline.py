
import pandas as pd
from sklearn.model_selection import train_test_split

def test_dataset_loading():
    df = pd.read_csv("set2_employee_attrition.csv")
    assert df.shape[0] > 0
    assert "attrition" in df.columns

def test_target_values():
    df = pd.read_csv("set2_employee_attrition.csv")
    values = set(df["attrition"].dropna().str.lower())
    assert values.issubset({"yes", "no"})

def test_data_split():
    X = pd.DataFrame({"age": range(20)})
    y = pd.Series([0, 1] * 10)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    assert len(X_train) > 0
    assert len(X_test) > 0

print("All tests completed")

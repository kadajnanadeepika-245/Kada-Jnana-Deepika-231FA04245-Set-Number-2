
import pandas as pd

# Load dataset
df = pd.read_csv("set2_employee_attrition.csv")

# Display records
print("First 5 Records:")
print(df.head())

# Dataset shape
print("\nDataset Shape:")
print(df.shape)

# Column names
print("\nColumn Names:")
print(df.columns.tolist())

# Data types
print("\nData Types:")
print(df.dtypes)

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# Summary statistics
print("\nSummary Statistics:")
print(df.describe(include="all"))

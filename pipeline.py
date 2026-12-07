from prefect import flow, task
import pandas as pd
import subprocess

@task
def load_data():
    df = pd.read_csv("set2_employee_attrition.csv")
    print("Data Loaded:", df.shape)
    return True

@task
def preprocess():
    print("Preprocessing Completed")

@task
def train():
    subprocess.run(["python", "train.py"], check=True)
    print("Training Completed")

@task
def evaluate():
    print("Evaluation Completed")

@flow(name="Employee Attrition Pipeline")
def employee_pipeline():
    load_data()
    preprocess()
    train()
    evaluate()

if __name__ == "__main__":
    employee_pipeline()
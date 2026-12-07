"""Prefect orchestration for reproducible generation, training and evaluation."""
from prefect import flow, task
import subprocess, sys

@task
def generate():
    subprocess.run([sys.executable, "-m", "src.generate_data"], check=True)

@task
def train_and_evaluate():
    subprocess.run([sys.executable, "-m", "src.train"], check=True)

@flow(name="precision-irrigation-mlops")
def mlops_flow():
    generate()
    train_and_evaluate()

if __name__ == "__main__":
    mlops_flow()

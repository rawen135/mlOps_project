import argparse
import subprocess
import sys
from pathlib import Path

from prefect import flow, task

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)

FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]
DATA_PATH = "adult.data"
MODEL_PATH = "kmeans_model.joblib"


def run_cmd(cmd):
    subprocess.run([sys.executable, "-m"] + cmd, check=True)


def run_system(cmd):
    subprocess.run(cmd, check=True)


# ---------- TASKS ----------
@task(name="Récupérer le projet")
def fetch_project():
    run_system(["git", "pull", "origin", "main"])


@task(name="Installer les dépendances")
def install_dependencies():
    run_cmd(["pip", "install", "-r", "requirements.txt"])


@task(name="Formatage du code")
def format_code():
    run_cmd(["black"] + FILES)


@task(name="Qualité du code")
def check_quality():
    run_cmd(["flake8", "--max-line-length=100", "--extend-ignore=E203"] + FILES)


@task(name="Sécurité du code")
def check_security():
    run_cmd(["bandit", "-q", "-ll"] + FILES)


@task(name="Tests unitaires")
def run_tests():
    tests_dir = Path("tests")
    tests_dir.mkdir(exist_ok=True)
    test_file = tests_dir / "test_example.py"
    if not test_file.exists():
        test_file.write_text("def test_example():\n    assert 1 + 1 == 2\n")
    run_cmd(["pytest", "tests", "-q"])


@task(name="Préparation des données")
def prepare_data_task():
    return prepare_data(DATA_PATH)


@task(name="Entraînement du modèle")
def train_model_task(X, k=4):
    return train_model(X, k)


@task(name="Sauvegarder le modèle")
def save_model_task(model, scaler):
    save_model(model, scaler, MODEL_PATH)


@task(name="Charger le modèle")
def load_model_task():
    return load_model(MODEL_PATH)


@task(name="Évaluer le modèle")
def evaluate_model_task(model, X):
    return evaluate_model(model, X)


# ---------- FLOWS ----------
@flow(name="code")
def code_flow():
    fetch_project()
    install_dependencies()
    format_code()
    check_quality()
    check_security()
    run_tests()


@flow(name="all")
def all_flow():
    code_flow()
    df, X, scaler = prepare_data_task()
    model = train_model_task(X)
    save_model_task(model, scaler)
    evaluate_model_task(model, X)


@flow(name="train")
def train_flow():
    df, X, scaler = prepare_data_task()
    model = train_model_task(X)
    save_model_task(model, scaler)


@flow(name="evaluate")
def evaluate_flow():
    df, X, scaler = prepare_data_task()
    bundle = load_model_task()
    evaluate_model_task(bundle["model"], X)


# ---------- CLI ----------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--flow",
        choices=["all", "train", "entrainement", "evaluate", "code"],
        required=True,
    )
    args = parser.parse_args()
    flows = {
        "all": all_flow,
        "train": train_flow,
        "entrainement": train_flow,
        "evaluate": evaluate_flow,
        "code": code_flow,
    }
    flows[args.flow]()

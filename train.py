import yaml
import mlflow
import joblib
import os

from src.data_ingestion import load_data
from src.preprocessing import split_data
from src.model_training import train_model
from src.evaluation import evaluate_model
from src.logger import get_logger

logger = get_logger()

with open("config/config.yaml", "r") as file:
    config = yaml.safe_load(file)

mlflow.set_experiment(config["mlflow"]["experiment_name"])

with mlflow.start_run():

    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)

    model = train_model(X_train, y_train)

    accuracy, report = evaluate_model(model, X_test, y_test)

    mlflow.log_param("model_type", config["model"]["type"])
    mlflow.log_metric("accuracy", accuracy)

    os.makedirs("artifacts", exist_ok=True)
    joblib.dump(model, "artifacts/model.pkl")

    mlflow.sklearn.log_model(model, "model")

    logger.info(f"Model Accuracy: {accuracy}")

    print("Training Complete!")

from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI()

model = joblib.load("artifacts/model.pkl")

class InputData(BaseModel):
    features: list[float]

@app.get("/")
def home():
    return {"message": "ML Model API Running"}

@app.post("/predict")
def predict(data: InputData):
    features = np.array(data.features).reshape(1, -1)
    prediction = model.predict(features)[0]

    result = "Malignant" if prediction == 1 else "Benign"

    return {
        "prediction": int(prediction),
        "label": result
    }

print("API is ready to serve predictions.")
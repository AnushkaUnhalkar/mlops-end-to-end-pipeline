import joblib
import numpy as np
import sys

MODEL_PATH = "artifacts/model.pkl"

def load_model():
    try:
        model = joblib.load(MODEL_PATH)
        return model
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)

def predict(features):
    model = load_model()

    features_array = np.array(features).reshape(1, -1)
    prediction = model.predict(features_array)

    return int(prediction[0])


if __name__ == "__main__":
    print("Breast Cancer Prediction Model")
    print("Enter 30 comma-separated feature values:")

    user_input = input(">> ")

    try:
        features = [float(x.strip()) for x in user_input.split(",")]
        if len(features) != 30:
            raise ValueError("You must enter exactly 30 feature values.")

        result = predict(features)

        if result == 1:
            print("Prediction: Malignant")
        else:
            print("Prediction: Benign")

    except Exception as e:
        print(f"Invalid input: {e}")

print("Prediction completed.")
### End-to-End ML Pipeline with MLOps

📌 Project Overview

This project demonstrates a complete Machine Learning lifecycle — from data ingestion to Docker-based deployment — using modern MLOps best practices.

It simulates an industry-grade ML workflow with modular architecture, experiment tracking, logging, API serving, containerization, and CI/CD automation.

🛠 Tech Stack
Python
Scikit-learn
MLflow
FastAPI
Docker
GitHub Actions

📂 Project Structure
mlops-ml-pipeline/
│
├── app.py
├── train.py
├── predict.py
├── requirements.txt
├── Dockerfile
├── README.md
│
├── config/
│   └── config.yaml
│
├── src/
│   ├── data_ingestion.py
│   ├── preprocessing.py
│   ├── model_training.py
│   ├── evaluation.py
│   ├── logger.py
│
├── artifacts/
│   └── model.pkl
│
└── .github/workflows/
    └── ci.yml

🔄 ML Pipeline Workflow
Data Ingestion
Data Preprocessing
Model Training
Model Evaluation
MLflow Experiment Tracking
Model Serialization
REST API Deployment
Docker Containerization

🖥️ Prerequisites
Python 3.9+
pip
Docker (optional, for containerization)
Git

▶️ How to Run Locally
1️⃣ Clone Repository
git clone <your-repo-url>
cd mlops-ml-pipeline

2️⃣ Create Virtual Environment (Recommended)
python -m venv venv

Activate:

Windows:
.\venv\Scripts\activate

Mac/Linux:
source venv/bin/activate

3️⃣ Install Dependencies
pip install -r requirements.txt

🏋️ Train the Model
python train.py

This will:
Train the model
Log experiments to MLflow
Save model to artifacts/model.pkl

📊 Run MLflow UI
mlflow ui

Open:
http://127.0.0.1:5000

<img width="1919" height="832" alt="image" src="https://github.com/user-attachments/assets/35f4b98e-898e-4d06-8f61-254ce988c7c2" />


🚀 Start FastAPI Server
uvicorn app:app --reload

<img width="1373" height="732" alt="image" src="https://github.com/user-attachments/assets/80a00c42-4f2e-4b7d-81c9-9d0113e11c1a" />


Open Swagger UI:
http://127.0.0.1:8000/docs

<img width="1895" height="819" alt="image" src="https://github.com/user-attachments/assets/85c2dd31-ca86-4ed8-9864-13bdd4e42b5a" />


💻 CLI Prediction
python predict.py
Enter 30 feature values when prompted.

<img width="1301" height="276" alt="image" src="https://github.com/user-attachments/assets/162652c0-5fee-483c-90b0-d80465312c06" />


🌐 Example API Request

POST request to:
http://127.0.0.1:8000/predict


Example JSON body:
{
  "features": [14.2, 20.5, 90.3, ...]
}


Response:
{
  "prediction": 1
}

🐳 Docker Deployment
Build Docker Image
docker build -t mlops-project .

Run Container
docker run -p 8000:8000 mlops-project

Access API:
http://127.0.0.1:8000/docs

🔁 CI/CD Pipeline
On every push to the main branch:
Install dependencies
Run training script
Validate pipeline execution

Configured via:
.github/workflows/ci.yml

📊 Model Details
Dataset: Breast Cancer Dataset (Scikit-learn)
Algorithm: Random Forest Classifier
Evaluation Metric: Accuracy Score

🎯 Industry-Level Features
✔ Modular architecture
✔ Structured logging
✔ MLflow experiment tracking
✔ REST API serving
✔ Docker containerization
✔ CI/CD automation

👩‍💻 Author
Anushka Rajendra Unhalkar

🚀 Future Improvements
Model Registry integration
Kubernetes deployment
Data Versioning with DVC
Monitoring with Prometheus & Grafana
Unit & integration testing
Cloud deployment (GCP / AWS)

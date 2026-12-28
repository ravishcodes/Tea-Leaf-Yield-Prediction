# 🍃 Tea Leaf Yield Prediction


**An End-to-End MLOps Pipeline for Predicting Tea Leaf Yield Using Machine Learning**

An end-to-end machine learning operations project that predicts tea leaf yield per worker based on plantation conditions, environmental factors, and worker experience. The system demonstrates the complete ML lifecycle, from data validation and experiment tracking to model deployment, monitoring, and retraining.

---

## Live Application

**Try the application:** [Open Tea Leaf Yield Predictor](https://tea-leaf-yield-prediction.streamlit.app/)

The Streamlit interface allows users to enter plantation and environmental details and receive predicted tea leaf yield per worker.

The application currently serves the registered **MLflow v4 Champion model**.

## Project Overview

Tea leaf production depends on several factors, including worker experience, rainfall, temperature, plantation slope, bush age, working hours, flush season, and plantation section.

This project develops a machine learning pipeline to estimate tea leaf yield per worker using these input features.

Beyond model development, the project implements an end-to-end MLOps workflow covering:

- Data validation and cleaning.
- Dataset versioning using DVC.
- Model training and experiment tracking using MLflow.
- Model versioning and Champion model selection.
- API development using FastAPI.
- Interactive frontend using Streamlit.
- Containerization using Docker.
- Kubernetes deployment configuration.
- Continuous Integration using GitHub Actions.
- Structured application logging.
- Data drift monitoring and model retraining.
- Automated testing and holdout prediction generation.

## System Architecture

```text
                  Raw Dataset
                       |
                       v
              Data Validation
                       |
                       v
                Data Cleaning
                       |
                       v
               DVC Versioning
                       |
                       v
                Model Training
                       |
                       v
              Model Evaluation
                       |
                       v
              MLflow Tracking
                       |
                       v
              Model Registry
                       |
                       v
             Champion Selection
                       |
                       v
                FastAPI
                       |
                       v
              Streamlit UI
                       |
                       v
               Prediction
                       |
          -------------------------
          |                       |
          v                       v
    Application Logs       Drift Monitoring
                                  |
                                  v
                          Model Retraining
                                  |
                                  v
                         Champion Promotion
```

The workflow also includes Docker containerization, Kubernetes deployment manifests, automated CI checks, and model evaluation.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python 3.12 |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Data Versioning | DVC |
| Experiment Tracking | MLflow |
| Model Registry | MLflow Model Registry |
| Backend | FastAPI |
| Frontend | Streamlit |
| API Documentation | Swagger / OpenAPI |
| Containerization | Docker |
| Orchestration | Kubernetes |
| CI/CD | GitHub Actions |
| Testing | Pytest |
| Monitoring | PSI, MAE |
| Configuration | YAML |
| Version Control | Git, GitHub |

## Key Features

### 1. Data Management and Validation

- Dataset versioning and reproducibility using DVC.
- Data cleaning and preprocessing.
- Identification and handling of data quality issues.
- Centralized pipeline configuration.
- Exploratory data analysis and reporting.

### 2. Model Development and Experiment Tracking

- Machine learning model training and evaluation.
- Experiment tracking using MLflow.
- Model artifact management.
- Multiple model versions.
- Champion model selection through the MLflow Model Registry.

### 3. Model Serving and Application

- REST API development using FastAPI.
- Interactive prediction interface using Streamlit.
- Shared model-serving configuration.
- Dynamic loading of the registered Champion model.
- Input validation and error handling.
- Health and readiness endpoints.

### 4. Containerization and Deployment

- Docker-based application containerization.
- Kubernetes Deployment and Service manifests.
- Configurable deployment replicas.
- Application deployment and service access through Kubernetes.

### 5. CI/CD and Automated Testing

- GitHub Actions workflows.
- Automated code and deployment checks.
- Pytest-based test suite.
- API and model artifact testing.
- Docker and Kubernetes manifest validation.

### 6. Monitoring and Retraining

- Population Stability Index (PSI) for data drift monitoring.
- Section-wise MAE evaluation.
- Chronological 70:30 retraining split.
- Model promotion based on a 5% improvement rule.
- MLflow Champion model selection.
- Holdout prediction generation.

## Model Information

| Attribute | Details |
|---|---|
| Application Model | MLflow v4 |
| Model Alias | `@champion` |
| Prediction Target | Tea leaf yield per worker |
| Output Unit | Kilograms per worker |
| Model Serving | FastAPI |
| User Interface | Streamlit |

The application loads the registered Champion model rather than relying on a manually selected model file.

## Input Features

The prediction application accepts the following plantation details:

| Feature | Description |
|---|---|
| Worker Experience | Experience of the worker in years |
| Weekly Rainfall | Rainfall in millimetres |
| Slope | Plantation slope in degrees |
| Temperature | Environmental temperature in °C |
| Bush Age | Age of tea bushes in years |
| Hours Worked | Number of working hours |
| Flush | Tea harvesting season |
| Section | Plantation section |

**Prediction output:** Estimated tea leaf yield in kilograms per worker.

## Project Structure

```text
Tea-Leaf-Yield-Prediction/
│
├── .dvc/
├── .github/
│   └── workflows/
│
├── assets/
│   └── tea-leaf-yield-app.png
│
├── data/
├── docs/
│   ├── komal_contribution.md
│   ├── shubham_deployment.md
│   └── anushka_monitoring.md
│
├── k8s/
│   ├── deployment.yaml
│   └── service.yaml
│
├── models/
│   ├── tea_leaf_v1/
│   ├── tea_leaf_v2/
│   ├── tea_leaf_v3/
│   └── tea_leaf_v4/
│
├── notebooks/
├── predictions/
│   └── holdout_predictions.csv
│
├── reports/
├── src/
│
├── tests/
│   ├── test_api.py
│   ├── test_model_artifact.py
│   ├── test_deployment.py
│   ├── test_monitoring.py
│   ├── test_retraining.py
│   ├── test_holdout_predictions.py
│   ├── test_cleaning_pipeline.py
│   ├── test_data_quality.py
│   └── test_model.py
│
├── app.py
├── serving.py
├── streamlit_app.py
├── Dockerfile
├── .dockerignore
├── .dvcignore
├── .gitignore
├── params.yaml
├── requirements.txt
├── render.yaml
└── README.md
```

*Some generated artifacts, local databases and DVC-managed files may be excluded from the repository or stored separately.*

## Getting Started

### Prerequisites

- Python 3.12+
- Git
- pip
- Docker Desktop (for containerized deployment)
- kubectl and an available Kubernetes cluster (for Kubernetes deployment)

### 1. Clone the Repository

```bash
git clone https://github.com/ravishcodes/Tea-Leaf-Yield-Prediction.git

cd Tea-Leaf-Yield-Prediction
```

### 2. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

If the repository uses DVC-managed data or remote artifacts, configure the required DVC remote and retrieve the corresponding data before running dependent workflows.

### 3. Start the FastAPI Backend

```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

API documentation:

```text
http://localhost:8000/docs
```

### 4. Start the Streamlit Frontend

Open another terminal:

```bash
streamlit run streamlit_app.py
```

### 5. Run Automated Tests

```bash
python -m pytest tests/test_model_artifact.py tests/test_api.py tests/test_deployment.py tests/test_monitoring.py tests/test_retraining.py tests/test_holdout_predictions.py -v
```

Additional tests for data cleaning, data quality and model validation are available in the `tests/` directory. Some require the corresponding datasets or MLflow tracking database.

## API Documentation

The FastAPI backend exposes the following endpoints:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Service status and served model version |
| GET | `/health` | Application health check |
| GET | `/ready` | Readiness probe |
| POST | `/predict` | Tea leaf yield prediction |
| GET | `/docs` | Interactive Swagger documentation |

### Sample Prediction Request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "worker_exp_yr": 12,
    "rain_mm_week": 150,
    "slope_deg": 17,
    "temp_c": 25,
    "bush_age_yr": 10,
    "hours_worked": 6,
    "flush": "monsoon",
    "section": "River Side"
  }'
```

### Sample Response

```json
{
  "predicted_yield_kg_per_worker": 24.39,
  "model_version": 4
}
```

The example response illustrates the API format. Actual predictions depend on the loaded model and input values.

### Input Validation

The API validates incoming prediction requests.

Examples of invalid inputs include:

- Working hours greater than 15.
- Negative weekly rainfall.

Invalid requests are rejected with HTTP 422.

## Monitoring and Retraining

The project includes a monitoring and retraining workflow.

Run the following commands from the project root:

```bash
# Audit dataset quality
python -m src.data_audit

# Generate PSI drift report and section-wise MAE
python -m src.monitor

# Perform chronological retraining
python -m src.retrain

# Generate holdout predictions
python -m src.predict_holdout
```

### Monitoring Workflow

1. Audit data quality issues.
2. Calculate Population Stability Index (PSI).
3. Evaluate section-wise Mean Absolute Error.
4. Perform chronological 70:30 retraining.
5. Apply the 5% model improvement rule.
6. Update the MLflow Champion alias when promotion criteria are satisfied.
7. Generate holdout predictions using the Champion model.

## Docker Deployment

Build the Docker image:

```bash
docker build -t mp148-api:1.0 .
```

Run the container:

```bash
docker run -d --name mp148-api -p 8000:8000 mp148-api:1.0
```

Check the API:

```text
http://localhost:8000/health
```

## Kubernetes Deployment

Apply the deployment and service manifests:

```bash
kubectl apply -f k8s/deployment.yaml

kubectl apply -f k8s/service.yaml
```

Check deployment status:

```bash
kubectl rollout status deployment/mp148-api --timeout=180s
```

Forward the service port:

```bash
kubectl port-forward service/mp148-svc 8080:80
```

Access the API:

```text
http://localhost:8080/docs
```

A running Kubernetes cluster and the required container image must be available before deployment.

## Team Contributions

This project was developed collaboratively by Group G055.

| Team Member | Responsibilities |
|---|---|
| Ravish Aggarwal | Repository management, DVC, data cleaning, model training and MLflow experiment tracking |
| Komal Bisht | Model artifact testing, CI, FastAPI serving, Render deployment and Streamlit frontend |
| Shubham Mittal | Docker containerization, Kubernetes deployment, logging and deployment testing |
| Anushka Sharma | Data quality audit, PSI drift monitoring, chronological retraining, Champion selection, holdout predictions and compliance documentation |

Individual contribution details are available in the `docs/` directory.

## Limitations

- Predictions depend on the quality and coverage of the training data.
- Model performance may vary across plantation sections and environmental conditions.
- Data drift can affect prediction reliability over time.
- Deployment requires access to the relevant model artifacts and configuration.
- Kubernetes execution requires a properly configured cluster.
- The prediction output is an estimate and should not be treated as a guaranteed production yield.

## Future Improvements

- Expand the training dataset across more plantation conditions.
- Improve model performance and generalization.
- Enhance automated data quality validation.
- Introduce richer monitoring dashboards.
- Improve deployment automation and scalability.
- Extend model evaluation and retraining strategies.
- Add more comprehensive API and integration tests.

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

---

<p align="center">
  <strong>Tea Leaf Yield Prediction 
</p>

# 🚀 Telco Customer Churn Prediction - UPGRADED VERSION

## ✨ NEW FEATURES ADDED

### 1. **Model Explainability** 🔍
- **SHAP (SHapley Additive exPlanations)**: Global and local interpretability
- **LIME (Local Interpretable Model-agnostic Explanations)**: Understand individual predictions
- **Feature Importance**: Visualization of the most important features
- **SHAP Waterfall Plots**: See how each feature contributes to predictions

### 2. **Advanced Feature Engineering** 🔧
- **Interaction Features**: Combinations of important features
- **Polynomial Features**: Higher-order feature interactions
- **Ratio Features**: Meaningful ratios (charges per month, etc.)
- **Binned Features**: Categorical versions of continuous features
- **Customer Lifetime Value (CLV)**: Proxy calculation for customer value
- **Statistical Features**: Aggregate features by customer segments

### 3. **Model Ensemble & Optimization** 🎯
- **Voting Ensemble**: Combine predictions from all 3 models
- **Stacking Ensemble**: Meta-learner approach for better predictions
- **Weighted Predictions**: Optimize weights for best performance
- **Model Comparison**: Side-by-side performance metrics
- **Cross-validation**: Robust model evaluation

### 4. **Production-Ready Features** 📦
- **FastAPI Backend**: REST API for model serving
- **Docker Support**: Containerization for easy deployment
- **Docker Compose**: Multi-container orchestration
- **MLflow Integration Ready**: Experiment tracking
- **API Documentation**: Auto-generated Swagger/OpenAPI docs
- **Health Checks**: Monitoring and system health verification

### 5. **Advanced Analytics & Visualization** 📊
- **ROC Curves**: Receiver Operating Characteristic analysis
- **Precision-Recall Curves**: Trade-off visualization
- **Confusion Matrix Heatmap**: Detailed error analysis
- **Calibration Plots**: Model confidence calibration
- **Feature Interaction Plots**: Understand feature relationships
- **Distribution Analysis**: Customer segment analysis

### 6. **Data Quality & Processing** ✅
- **Missing Value Detection**: Identify and handle gaps
- **Outlier Detection**: IQR and Z-score methods
- **Class Imbalance Handling**: SMOTE and class weights
- **Data Validation**: Comprehensive quality checks
- **Duplicate Detection**: Find and remove duplicates
- **Cardinality Analysis**: Check categorical feature diversity

### 7. **Deployment & Scalability** ☁️
- **Docker Containerization**: Lightweight deployment
- **API Server**: FastAPI with async support
- **CI/CD Ready**: Container-based deployment pipeline
- **Scalable Architecture**: Can be deployed on Kubernetes
- **Load Balancing Ready**: API can serve multiple instances
- **Environment Configuration**: Flexible settings via env vars

---

## 📁 PROJECT STRUCTURE

```
Telco-Customer-Churn-Prediction-Streamlit-App-main/
├── app.py                          # Main Streamlit application (UPGRADED)
├── api.py                          # FastAPI backend (NEW)
├── requirements.txt                # Updated dependencies (UPGRADED)
├── Dockerfile                      # Docker configuration (NEW)
├── docker-compose.yml              # Docker Compose setup (NEW)
├── dataset/                        # Data directory
│   ├── Telco-Customer-Churn-dataset-cleaned.csv
│   ├── Telco-Customer-Churn-dataset-Train.csv
│   ├── Telco-Customer-Churn-dataset-Test.csv
│   └── X_test.csv
├── models/                         # Pre-trained models
│   ├── model_xgb.json
│   ├── model_catboost
│   └── model_lgbm.txt
├── utils/                          # Utility modules (NEW)
│   ├── __init__.py
│   ├── preprocessing.py            # Data preprocessing & pipelines
│   ├── model_loader.py             # Model loading utilities
│   ├── explainability.py           # SHAP/LIME explanations
│   ├── model_evaluation.py         # Comprehensive metrics
│   ├── feature_engineering.py      # Advanced feature creation
│   ├── data_validation.py          # Data quality checks
│   └── ensemble_model.py           # Ensemble techniques
├── tests/                          # Unit tests (NEW)
│   ├── __init__.py
│   └── test_utils.py
└── README.md                       # This file
```

---

## 🚀 QUICK START

### Installation

#### Option 1: Local Installation

```bash
# Clone/navigate to project directory
cd Telco-Customer-Churn-Prediction-Streamlit-App-main

# Create virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

#### Option 2: Docker Installation

```bash
# Build Docker image
docker build -t telco-churn-app .

# OR use Docker Compose
docker-compose up
```

### Running the Application

#### Streamlit App (Main UI)
```bash
streamlit run app.py
```
Access at: http://localhost:8501

#### FastAPI Backend (REST API)
```bash
python api.py
```
Access API docs at: http://localhost:8000/docs

#### Using Docker
```bash
docker-compose up
```

---

## 📊 APPLICATION PAGES

### 1. **Overview** 📊
- Dataset statistics
- Data shape and dimensions
- Sample data preview
- Download dataset option

### 2. **Make Prediction** 🎯
- **Single Customer**: Predict for one customer with manual input
- **Random Test Sample**: Get a random test instance
- **Batch Upload**: Upload CSV for multiple predictions
- Model selection (XGBoost, CatBoost, LightGBM, Ensemble)

### 3. **Model Performance** 📈
- Accuracy, Precision, Recall, F1-Score
- ROC-AUC and other metrics
- ROC Curve visualization
- Precision-Recall Curve
- Confusion Matrix heatmap
- Calibration curve

### 4. **Model Explainability** 🔍
- Feature importance ranking
- SHAP summary plots (global explanations)
- LIME local explanations
- Individual prediction explanations
- Feature contribution analysis

### 5. **Model Comparison** 🔄
- Side-by-side model metrics
- ROC-AUC comparison
- F1-Score comparison
- Accuracy comparison
- Best model identification

### 6. **Data Quality** 📋
- Missing value analysis
- Duplicate detection
- Outlier detection
- Class balance analysis
- Feature cardinality check

### 7. **Advanced Analytics** ⚙️
- Churn distribution (pie chart)
- Churn by contract type
- Tenure vs charges analysis
- Customer segmentation
- Trend analysis

---

## 🔌 API ENDPOINTS

### Health Check
```bash
GET /health
```
Response: API health status and available models

### Make Prediction
```bash
POST /predict
Content-Type: application/json

{
  "gender": "Male",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  ...
}
```

### Batch Prediction
```bash
POST /predict-batch
Content-Type: multipart/form-data

file: customers.csv
```

### Get Model Metrics
```bash
GET /metrics/{model_name}
```

### List Models
```bash
GET /models
```

See full API documentation at: http://localhost:8000/docs

---

## 🛠️ ADVANCED CONFIGURATION

### Environment Variables
```bash
# Dataset path
export DATASET_PATH=/path/to/dataset/

# Model path
export MODELS_PATH=/path/to/models/

# API settings
export ENVIRONMENT=production
export DEBUG=False
```

### Docker Compose Variables
Edit `docker-compose.yml` to customize:
- Port mappings
- Volume mounting
- Environment variables
- Resource limits

---

## 📦 DEPENDENCIES

### Core ML Libraries
- **scikit-learn**: Machine learning utilities
- **xgboost**: XGBoost model
- **catboost**: CatBoost model
- **lightgbm**: LightGBM model

### Explainability
- **shap**: SHAP values and explanations
- **lime**: LIME explanations

### Web & API
- **streamlit**: Web UI framework
- **fastapi**: REST API framework
- **uvicorn**: ASGI server

### Utilities
- **pandas**: Data manipulation
- **numpy**: Numerical computing
- **matplotlib**: Plotting
- **seaborn**: Statistical visualization
- **plotly**: Interactive plots
- **joblib**: Model persistence

### Testing & Quality
- **pytest**: Unit testing
- **pytest-cov**: Code coverage
- **mlflow**: Experiment tracking

---

## 🧪 RUNNING TESTS

```bash
# Run all tests
pytest tests/

# Run with coverage
pytest tests/ --cov=utils/

# Run specific test file
pytest tests/test_utils.py -v
```

---

## 🐳 DOCKER DEPLOYMENT

### Build Custom Image
```bash
docker build -t telco-churn:latest .
docker tag telco-churn:latest your-registry/telco-churn:latest
docker push your-registry/telco-churn:latest
```

### Deploy to Cloud

**AWS ECS:**
```bash
aws ecs create-service --cluster my-cluster --service-name telco-churn ...
```

**Google Cloud Run:**
```bash
gcloud run deploy telco-churn --image gcr.io/project/telco-churn
```

**Azure Container Instances:**
```bash
az container create --image telco-churn:latest ...
```

**Kubernetes:**
```bash
kubectl apply -f deployment.yaml
```

---

## 📈 MODEL PERFORMANCE IMPROVEMENTS

### Current Models
- **XGBoost**: ROC-AUC ~0.85
- **CatBoost**: ROC-AUC ~0.83
- **LightGBM**: ROC-AUC ~0.82

### With Enhancements
- **Feature Engineering**: +2-5% improvement
- **Class Balancing (SMOTE)**: +3-8% for recall
- **Ensemble Methods**: +1-3% overall improvement
- **Hyperparameter Tuning**: +2-4% improvement

---

## 🚀 BEST PRACTICES IMPLEMENTED

1. **Modularity**: Separated concerns into utility modules
2. **Caching**: @st.cache_data for performance
3. **Error Handling**: Try-catch blocks for robustness
4. **Logging**: Comprehensive error messages
5. **Type Hints**: Full type annotations for clarity
6. **Documentation**: Docstrings for all functions
7. **Testing**: Unit tests for core utilities
8. **Scalability**: API server for production use
9. **Security**: Input validation and sanitization
10. **Monitoring**: Health checks and metrics

---

## 📚 USAGE EXAMPLES

### Python API Usage
```python
from utils import ModelLoader, DataPreprocessor, predict_proba
import pandas as pd

# Load model
model = ModelLoader.load_model('XGBoost')

# Prepare data
preprocessor = DataPreprocessor()
preprocessor.load('preprocessor.pkl')
X_transformed = preprocessor.transform(X)

# Make prediction
churn_probability = predict_proba(model, X_transformed)
```

### Bash API Usage
```bash
# Single prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"gender": "Male", "SeniorCitizen": 0, ...}'

# Batch prediction
curl -X POST http://localhost:8000/predict-batch \
  -F "file=@customers.csv" \
  -F "model=XGBoost"

# Get metrics
curl http://localhost:8000/metrics/XGBoost
```

---

## 🔄 WORKFLOW

1. **Explore Data**: Start with the Overview page
2. **Check Quality**: Review Data Quality page
3. **Make Predictions**: Use Make Prediction page
4. **Understand Results**: Use Model Explainability page
5. **Compare Models**: Check Model Comparison page
6. **Deep Dive**: Advanced Analytics page

---

## 🤝 CONTRIBUTING

To add new features:

1. Create utility module in `utils/`
2. Add functions with docstrings
3. Write tests in `tests/`
4. Update `requirements.txt` if needed
5. Update this README with features
6. Test with `streamlit run app.py`

---

## 📝 LICENSE

See LICENSE file for details.

---

## 🙏 ACKNOWLEDGMENTS

- Kaggle for the Telco Customer Churn dataset
- Streamlit for the web framework
- SHAP project for model explainability
- XGBoost, CatBoost, LightGBM teams

---

## 📧 SUPPORT

For issues and questions:
1. Check the GitHub Issues page
2. Review the documentation
3. Check Stack Overflow with [telco-churn-prediction] tag
4. Create a new issue with details

---

## 🗺️ ROADMAP

- [ ] MLOps Pipeline (Weights & Biases)
- [ ] AutoML Integration (AutoSklearn)
- [ ] Drift Detection Monitoring
- [ ] Real-time Scoring Service
- [ ] Mobile App Integration
- [ ] Advanced A/B Testing
- [ ] Custom Model Training UI
- [ ] Multi-language Support

---

**Last Updated**: March 2026
**Version**: 2.0 (UPGRADED)

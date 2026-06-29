# 🚀 QUICK START GUIDE

## Installation (30 seconds)

### Option A: Local (Recommended for Development)

```bash
# 1. Navigate to project
cd Telco-Customer-Churn-Prediction-Streamlit-App-main

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Install requirements
pip install -r requirements.txt

# 4. Run application
streamlit run app.py
```

✅ App opens at: http://localhost:8501

### Option B: Docker (Recommended for Production)

```bash
# 1. Build and run
docker-compose up

# 2. Access
# Streamlit: http://localhost:8501
# API: http://localhost:8000/docs
```

✅ Done! Both services are running.

---

## First Steps

### 1. Explore the Data (2 minutes)
- Click **📊 Overview** in sidebar
- See dataset statistics
- Download the data

### 2. Make Your First Prediction (3 minutes)
- Click **🎯 Make Prediction**
- Choose "Single Customer" or "Random Test Sample"
- Select a model (try XGBoost first)
- Click **Predict**

### 3. Check Model Performance (2 minutes)
- Click **📈 Model Performance**
- Select a model
- See ROC curve, confusion matrix, and metrics

### 4. Understand Predictions (3 minutes)
- Click **🔍 Model Explainability**
- See feature importance
- Understand which features drive predictions

### 5. Compare All Models (2 minutes)
- Click **🔄 Model Comparison**
- See side-by-side performance
- Find the best model

---

## API Usage (for developers)

### Get Prediction via API

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Male",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 65.5,
    "TotalCharges": 1200.0
  }'
```

### Batch Prediction

```bash
curl -X POST http://localhost:8000/predict-batch \
  -F "file=@customers.csv" \
  -F "model=XGBoost"
```

### View API Docs

Visit: http://localhost:8000/docs

---

## Project Structure

```
📦 Project Root
├── 📱 app.py                 ← Main Streamlit app [START HERE]
├── 🔌 api.py                 ← REST API (FastAPI)
├── requirements.txt          ← Dependencies
├── Dockerfile                ← Docker config
├── docker-compose.yml        ← Multi-container setup
├── config.ini                ← Configuration file
│
├── 📁 utils/                 ← Core modules
│   ├── preprocessing.py      ← Data preprocessing
│   ├── model_loader.py        ← Model loading
│   ├── explainability.py      ← SHAP/LIME
│   ├── model_evaluation.py    ← Metrics
│   ├── feature_engineering.py ← Feature creation
│   ├── data_validation.py     ← Data quality
│   └── ensemble_model.py      ← Model ensembles
│
├── 📁 dataset/               ← Data files
├── 📁 models/                ← Pre-trained models
├── 📁 tests/                 ← Unit tests
└── 📄 docs/                  ← Documentation
```

---

## What's New? ✨

### Before (Basic Version)
- ❌ Only single model at a time
- ❌ No model explanations
- ❌ Limited metrics
- ❌ Basic UI

### After (Upgraded Version) ✅
- ✅ **SHAP Explainability**: Understand why models predict churn
- ✅ **Ensemble Models**: Combine 3 models for better predictions
- ✅ **Advanced Analytics**: ROC, Precision-Recall, Calibration curves
- ✅ **Data Quality**: Comprehensive validation checks
- ✅ **REST API**: Production-ready FastAPI backend
- ✅ **Docker Ready**: One-click deployment
- ✅ **Feature Engineering**: Advanced feature creation
- ✅ **Model Comparison**: Side-by-side metrics
- ✅ **Batch Predictions**: Process multiple customers at once
- ✅ **Professional UI**: Better visualizations and UX

---

## Tips & Tricks

### 🚀 For the Impatient
```bash
# Start everything with one command
docker-compose up -d
# Wait 30 seconds, then visit http://localhost:8501
```

### 📊 For Data Scientists
```python
# Access models programmatically
from utils import ModelLoader, predict_proba
import pandas as pd

model = ModelLoader.load_model('XGBoost')
predictions = predict_proba(model, X_test)
```

### 🔬 For Researchers
```python
# Use SHAP for model interpretability
from utils import ModelExplainer
explainer = ModelExplainer(model, X_train)
explainer.plot_feature_importance()
explainer.plot_shap_waterfall(X_test, instance_idx=0)
```

### 🏗️ For DevOps
```bash
# Deploy to any cloud
docker build -t my-registry/telco-churn .
docker push my-registry/telco-churn

# Then deploy with Kubernetes, Docker Swarm, 
# AWS ECS, Google Cloud Run, Azure Container Instances, etc.
```

---

## Common Questions

### Q: Which model should I use?
**A:** Start with XGBoost (fastest). Use Ensemble for best accuracy.

### Q: How do I understand predictions?
**A:** Use 🔍 Model Explainability page. SHAP shows feature importance.

### Q: Can I use this in production?
**A:** Yes! Use the REST API (api.py) with Docker and load balancing.

### Q: How do I add my own predictions?
**A:** Go to 🎯 Make Prediction → Single Customer. Fill in details and predict.

### Q: Can I upload customer data for batch processing?
**A:** Yes! Use the API: `POST /predict-batch` with your CSV file.

### Q: How do I monitor the API?
**A:** Visit `/health` endpoint. Check Docker logs: `docker logs telco-churn`

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| Port 8501 already in use | Change in `config.ini` or kill: `lsof -i :8501; kill -9 PID` |
| Models not loading | Ensure `models/` folder exists with all 3 model files |
| Out of memory | Increase Docker memory: `docker-compose.yml` `mem_limit: 4g` |
| Slow predictions | Use XGBoost (fastest). Cache data with `@st.cache_data` |
| SHAP not working | First run is slow. It caches automatically. Be patient. |

---

## Next Steps

1. ✅ Run the app
2. ✅ Explore the data
3. ✅ Make a prediction
4. ✅ Understand the model
5. ✅ Deploy to cloud (optional)

---

## Resources

- 📚 **Docs**: See `UPGRADE_README.md` for full documentation
- 🚀 **Deployment**: See `DEPLOYMENT_GUIDE.md` for cloud setup
- 🧪 **Tests**: Run `pytest tests/ -v` to validate setup
- 🔗 **API Docs**: http://localhost:8000/docs when API is running

---

**🎉 You're all set! Enjoy the upgraded application!**

Need help? Check the full documentation in the repo.

---

*Version 2.0 (Upgraded) - March 2026*

"""
FastAPI backend for Telco Churn Prediction
Serves models via REST API for production deployment.
"""

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional
import pandas as pd
import numpy as np
import io

from utils import (
    ModelLoader, DataPreprocessor, ModelEvaluator, 
    predict_proba
)

# Initialize FastAPI app
app = FastAPI(
    title="Telco Churn Prediction API",
    description="Production API for customer churn prediction",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load training data for preprocessing
import os
dataset_path = os.getenv('DATASET_PATH', 'dataset/')

try:
    df_train = pd.read_csv(f'{dataset_path}Telco-Customer-Churn-dataset-Train.csv', index_col=0)
    df_test = pd.read_csv(f'{dataset_path}Telco-Customer-Churn-dataset-Test.csv', index_col=0)
except:
    print("Warning: Could not load training data")
    df_train = None
    df_test = None

# Initialize models cache
models_cache = {}


# Request/Response Models
class CustomerProfile(BaseModel):
    """Customer profile for prediction."""
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float


class PredictionResponse(BaseModel):
    """Prediction response model."""
    model: str
    churn_probability: float
    churn_predicted: bool
    confidence: float
    customer_segment: Optional[str] = None


class BatchPredictionResponse(BaseModel):
    """Batch prediction response."""
    model: str
    total_records: int
    churn_count: int
    churn_rate: float
    predictions: List[PredictionResponse]


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    version: str
    available_models: List[str]


# Helper functions
def get_preprocessor():
    """Get or create preprocessor."""
    if df_train is None:
        raise RuntimeError("Training data not loaded")
    
    X = df_train.drop("Churn", axis=1)
    preprocessor = DataPreprocessor()
    preprocessor.fit(X)
    return preprocessor


def get_model(model_name: str):
    """Load model with caching."""
    if model_name not in models_cache:
        models_cache[model_name] = ModelLoader.load_model(model_name)
    return models_cache[model_name]


# API Endpoints

@app.get("/", tags=["Health"])
async def root():
    """Root endpoint."""
    return {
        "message": "Telco Churn Prediction API",
        "version": "1.0.0",
        "docs": "/docs"
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "version": "1.0.0",
        "available_models": ["XGBoost", "CatBoost", "LightGBM"]
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Predictions"])
async def predict_churn(customer: CustomerProfile, model: str = "XGBoost"):
    """
    Predict customer churn.
    
    Args:
        customer: Customer profile data
        model: Model to use (XGBoost, CatBoost, LightGBM)
    
    Returns:
        Prediction with probability and confidence
    """
    try:
        # Validate model
        if model not in ["XGBoost", "CatBoost", "LightGBM"]:
            raise HTTPException(status_code=400, detail=f"Unknown model: {model}")
        
        # Convert to dataframe
        customer_dict = customer.dict()
        df = pd.DataFrame([customer_dict])
        
        # Load preprocessor and transform
        preprocessor = get_preprocessor()
        df_transformed = preprocessor.transform(df)
        
        # Load model and predict
        clf = get_model(model)
        pred_proba = predict_proba(clf, df_transformed)[0]
        
        # Customer segment (based on tenure and charges)
        if customer.tenure < 12:
            segment = "New Customer"
        elif customer.tenure < 24:
            segment = "Early Adopter"
        elif customer.tenure < 48:
            segment = "Loyal Customer"
        else:
            segment = "Very Loyal Customer"
        
        return PredictionResponse(
            model=model,
            churn_probability=float(pred_proba),
            churn_predicted=bool(pred_proba > 0.5),
            confidence=float(max(pred_proba, 1 - pred_proba)),
            customer_segment=segment
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict-batch", response_model=BatchPredictionResponse, tags=["Predictions"])
async def predict_batch(file: UploadFile = File(...), model: str = "XGBoost"):
    """
    Batch predict from CSV file.
    
    Args:
        file: CSV file with customer data
        model: Model to use
    
    Returns:
        Batch prediction results
    """
    try:
        # Read CSV
        content = await file.read()
        df = pd.read_csv(io.StringIO(content.decode()))
        
        # Load preprocessor and transform
        preprocessor = get_preprocessor()
        df_transformed = preprocessor.transform(df)
        
        # Load model and predict
        clf = get_model(model)
        predictions_proba = predict_proba(clf, df_transformed)
        
        # Create predictions
        predictions = []
        churn_count = 0
        
        for idx, prob in enumerate(predictions_proba):
            churn_predicted = bool(prob > 0.5)
            if churn_predicted:
                churn_count += 1
            
            predictions.append(PredictionResponse(
                model=model,
                churn_probability=float(prob),
                churn_predicted=churn_predicted,
                confidence=float(max(prob, 1 - prob))
            ))
        
        return BatchPredictionResponse(
            model=model,
            total_records=len(df),
            churn_count=churn_count,
            churn_rate=churn_count / len(df),
            predictions=predictions
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/models", tags=["Models"])
async def list_models():
    """List available models."""
    return {
        "available_models": ["XGBoost", "CatBoost", "LightGBM"],
        "ensemble_available": True,
        "explainability_available": True
    }


@app.get("/metrics/{model}", tags=["Evaluation"])
async def get_model_metrics(model: str):
    """Get model performance metrics."""
    try:
        if df_test is None:
            raise RuntimeError("Test data not loaded")
        
        X_test = df_test.drop("Churn", axis=1)
        y_test = (df_test['Churn'].values == 'Yes').astype(int)
        
        preprocessor = get_preprocessor()
        X_test_transformed = preprocessor.transform(X_test)
        
        clf = get_model(model)
        y_pred_proba = predict_proba(clf, X_test_transformed)
        y_pred = (y_pred_proba > 0.5).astype(int)
        
        metrics = ModelEvaluator.get_all_metrics(y_test, y_pred, y_pred_proba)
        
        return {
            "model": model,
            "metrics": metrics,
            "test_set_size": len(y_test),
            "churn_count": int(y_test.sum())
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )

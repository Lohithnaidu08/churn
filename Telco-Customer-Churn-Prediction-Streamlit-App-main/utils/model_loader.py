"""
Model loading and management utilities.
"""

import xgboost as xgb
from catboost import CatBoostClassifier
import lightgbm as lgbm
from typing import Union
import numpy as np


class ModelLoader:
    """Load and manage pre-trained models."""
    
    @staticmethod
    def load_model(model_name: str):
        """
        Load a pre-trained model by name.
        
        Args:
            model_name: One of 'XGBoost', 'CatBoost', 'LightGBM'
        
        Returns:
            Loaded model
        """
        if model_name == 'XGBoost':
            clf = xgb.XGBClassifier()
            clf.load_model("models/model_xgb.json")
        elif model_name == 'CatBoost':
            clf = CatBoostClassifier()
            clf.load_model('models/model_catboost')
        elif model_name == 'LightGBM':
            clf = lgbm.Booster(model_file='models/model_lgbm.txt')
        else:
            raise ValueError(f"Unknown model: {model_name}")
        
        return clf
    
    @staticmethod
    def get_available_models() -> list:
        """Return list of available models."""
        return ['XGBoost', 'CatBoost', 'LightGBM']


def predict_proba(clf, X) -> np.ndarray:
    """Get prediction probabilities, handling different model APIs."""
    try:
        # XGBoost and CatBoost
        return clf.predict_proba(X)[:, 1]
    except AttributeError:
        # LightGBM
        return clf.predict(X)


def predict(clf, X) -> np.ndarray:
    """Get class predictions."""
    try:
        return clf.predict(X)
    except:
        # For LightGBM
        proba = clf.predict(X)
        return (proba > 0.5).astype(int)


def get_feature_importance(clf, feature_names: list = None) -> dict:
    """Extract feature importance from model."""
    importance_dict = {}
    
    try:
        if hasattr(clf, 'feature_importances_'):
            importances = clf.feature_importances_
        elif hasattr(clf, 'feature_importance'):
            importances = clf.feature_importance()
        else:
            return {}
        
        if feature_names is None:
            feature_names = [f"Feature {i}" for i in range(len(importances))]
        
        importance_dict = dict(zip(feature_names, importances))
        # Sort by importance
        importance_dict = dict(sorted(importance_dict.items(), key=lambda x: x[1], reverse=True))
        
    except Exception as e:
        print(f"Error extracting feature importance: {e}")
    
    return importance_dict

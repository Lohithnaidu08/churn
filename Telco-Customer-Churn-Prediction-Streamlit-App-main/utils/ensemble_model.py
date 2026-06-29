"""
Model ensemble and stacking utilities for combining multiple models.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import VotingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from typing import List, Dict, Tuple
from sklearn.model_selection import cross_val_score
import xgboost as xgb
from catboost import CatBoostClassifier
import lightgbm as lgbm


class EnsembleBuilder:
    """Build ensemble models combining multiple base models."""
    
    def __init__(self):
        self.models = {}
        self.ensemble = None
    
    def load_base_models(self, model_paths: Dict[str, str]):
        """Load pre-trained base models."""
        models = {}
        
        if 'xgboost' in model_paths:
            clf = xgb.XGBClassifier()
            clf.load_model(model_paths['xgboost'])
            models['xgboost'] = ('xgb', clf)
        
        if 'catboost' in model_paths:
            clf = CatBoostClassifier(verbose=False)
            clf.load_model(model_paths['catboost'])
            models['catboost'] = ('cb', clf)
        
        if 'lightgbm' in model_paths:
            clf = lgbm.Booster(model_file=model_paths['lightgbm'])
            models['lightgbm'] = ('lgbm', clf)
        
        self.models = models
        return self
    
    def create_voting_ensemble(self, voting: str = 'soft', weights: List[float] = None):
        """
        Create voting classifier ensemble.
        
        Args:
            voting: 'hard' or 'soft'
            weights: Weights for each model
        """
        estimators = [(name, model) for name, model in self.models.values()]
        
        self.ensemble = VotingClassifier(
            estimators=estimators,
            voting=voting,
            weights=weights
        )
        
        return self.ensemble
    
    def create_stacking_ensemble(self, cv: int = 5):
        """
        Create stacking classifier ensemble.
        Requires training data to fit.
        """
        estimators = [(name, model) for name, model in self.models.values()]
        
        final_estimator = LogisticRegression(max_iter=1000)
        
        self.ensemble = StackingClassifier(
            estimators=estimators,
            final_estimator=final_estimator,
            cv=cv
        )
        
        return self.ensemble
    
    def fit_ensemble(self, X_train: pd.DataFrame, y_train: np.ndarray):
        """Fit the ensemble model."""
        if self.ensemble is None:
            self.create_voting_ensemble()
        
        self.ensemble.fit(X_train, y_train)
        return self
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Get prediction probabilities."""
        if self.ensemble is None:
            raise ValueError("Ensemble not created. Call create_voting_ensemble() first.")
        
        return self.ensemble.predict_proba(X)[:, 1]
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Get class predictions."""
        if self.ensemble is None:
            raise ValueError("Ensemble not created. Call create_voting_ensemble() first.")
        
        return self.ensemble.predict(X)
    
    def get_feature_importances(self) -> Dict:
        """Get feature importances from base models."""
        importances = {}
        
        for model_name, (short_name, model) in self.models.items():
            try:
                if hasattr(model, 'feature_importances_'):
                    importances[model_name] = model.feature_importances_
                elif hasattr(model, 'feature_importance'):
                    importances[model_name] = model.feature_importance()
            except:
                pass
        
        return importances


def create_weighted_predictions(predictions_dict: Dict[str, np.ndarray], 
                              weights: Dict[str, float] = None) -> np.ndarray:
    """
    Create weighted ensemble predictions.
    
    Args:
        predictions_dict: Dictionary of model names and their predictions
        weights: Dictionary of model weights (must sum to 1)
    
    Returns:
        Weighted ensemble predictions
    """
    if weights is None:
        weights = {name: 1/len(predictions_dict) for name in predictions_dict.keys()}
    
    weighted_pred = np.zeros_like(list(predictions_dict.values())[0], dtype=float)
    
    for model_name, predictions in predictions_dict.items():
        weighted_pred += weights.get(model_name, 0) * predictions
    
    return weighted_pred


def optimize_ensemble_weights(models_dict: Dict, X_val: pd.DataFrame, 
                             y_val: np.ndarray, metric: str = 'roc_auc') -> Dict:
    """
    Optimize ensemble weights using validation set.
    
    Args:
        models_dict: Dictionary of models
        X_val: Validation features
        y_val: Validation target
        metric: Metric to optimize ('roc_auc', 'f1', 'accuracy')
    
    Returns:
        Optimized weights dictionary
    """
    from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
    from scipy.optimize import minimize
    
    # Get predictions from each model
    predictions = {}
    for name, model in models_dict.items():
        try:
            predictions[name] = model.predict_proba(X_val)[:, 1]
        except:
            predictions[name] = model.predict(X_val)
    
    def objective_function(weights):
        """Objective function to minimize (negative metric)."""
        weights = np.array(weights)
        weights = weights / weights.sum()  # Normalize
        
        ensemble_pred = sum(w * pred for w, pred in zip(weights, predictions.values()))
        ensemble_pred_binary = (ensemble_pred > 0.5).astype(int)
        
        if metric == 'roc_auc':
            score = roc_auc_score(y_val, ensemble_pred)
        elif metric == 'f1':
            score = f1_score(y_val, ensemble_pred_binary)
        else:
            score = accuracy_score(y_val, ensemble_pred_binary)
        
        return -score  # Negative because we minimize
    
    # Initial weights (equal)
    initial_weights = np.ones(len(predictions)) / len(predictions)
    
    # Constraints: weights must be positive and sum to 1
    constraints = {'type': 'eq', 'fun': lambda w: w.sum() - 1}
    bounds = [(0, 1) for _ in range(len(predictions))]
    
    result = minimize(
        objective_function,
        initial_weights,
        method='SLSQP',
        bounds=bounds,
        constraints=constraints
    )
    
    optimal_weights = result.x / result.x.sum()
    
    return dict(zip(predictions.keys(), optimal_weights))


def compare_model_predictions(models_dict: Dict, X_test: pd.DataFrame, 
                             y_test: np.ndarray) -> pd.DataFrame:
    """Compare predictions from multiple models."""
    from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
    
    results = []
    predictions_dict = {}
    
    for model_name, model in models_dict.items():
        try:
            y_pred_proba = model.predict_proba(X_test)[:, 1]
        except:
            y_pred_proba = model.predict(X_test)
        
        y_pred = (y_pred_proba > 0.5).astype(int)
        predictions_dict[model_name] = y_pred_proba
        
        results.append({
            'Model': model_name,
            'ROC-AUC': roc_auc_score(y_test, y_pred_proba),
            'F1-Score': f1_score(y_test, y_pred),
            'Accuracy': accuracy_score(y_test, y_pred)
        })
    
    return pd.DataFrame(results), predictions_dict

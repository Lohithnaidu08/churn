"""
Model explainability using SHAP, LIME, and feature importance.
"""

import pandas as pd
import numpy as np
import shap
import lime
import lime.lime_tabular
from typing import Tuple, Dict
import matplotlib.pyplot as plt
import streamlit as st


class ModelExplainer:
    """Comprehensive model explainability using SHAP and LIME."""
    
    def __init__(self, model, X_train: pd.DataFrame, feature_names: list = None):
        """
        Initialize explainer.
        
        Args:
            model: Trained model
            X_train: Training data for background
            feature_names: List of feature names
        """
        self.model = model
        self.X_train = X_train
        self.feature_names = feature_names or X_train.columns.tolist()
        self.explainer_shap = None
        self.explainer_lime = None
    
    def get_shap_explainer(self):
        """Get or create SHAP explainer."""
        if self.explainer_shap is None:
            try:
                # Use KernelExplainer for compatibility with all model types
                def predict_func(X):
                    try:
                        return self.model.predict_proba(X)[:, 1]
                    except:
                        return self.model.predict(X)
                
                # Sample background data for efficiency
                background_data = shap.sample(self.X_train, min(100, len(self.X_train)))
                self.explainer_shap = shap.KernelExplainer(predict_func, background_data)
            except Exception as e:
                st.error(f"Error creating SHAP explainer: {e}")
        
        return self.explainer_shap
    
    def get_lime_explainer(self):
        """Get or create LIME explainer."""
        if self.explainer_lime is None:
            try:
                def predict_func(X):
                    try:
                        return self.model.predict_proba(X)
                    except:
                        proba = self.model.predict(X)
                        return np.column_stack([1 - proba, proba])
                
                self.explainer_lime = lime.lime_tabular.LimeTabularExplainer(
                    X_train=self.X_train.values,
                    feature_names=self.feature_names,
                    mode='classification',
                    random_state=42
                )
            except Exception as e:
                st.error(f"Error creating LIME explainer: {e}")
        
        return self.explainer_lime
    
    def explain_prediction_shap(self, X: pd.DataFrame, instance_idx: int = 0):
        """
        Explain a single prediction using SHAP.
        
        Args:
            X: Input data
            instance_idx: Index of instance to explain
        
        Returns:
            SHAP values and expected value
        """
        explainer = self.get_shap_explainer()
        if explainer is None:
            return None, None
        
        shap_values = explainer.shap_values(X.iloc[[instance_idx]])
        expected_value = explainer.expected_value
        
        return shap_values, expected_value
    
    def explain_prediction_lime(self, X: pd.DataFrame, instance_idx: int = 0):
        """
        Explain a single prediction using LIME.
        
        Args:
            X: Input data
            instance_idx: Index of instance to explain
        
        Returns:
            LIME explanation object
        """
        explainer = self.get_lime_explainer()
        if explainer is None:
            return None
        
        def predict_func(X):
            try:
                return self.model.predict_proba(X)
            except:
                proba = self.model.predict(X)
                return np.column_stack([1 - proba, proba])
        
        exp = explainer.explain_instance(
            X.iloc[instance_idx].values,
            predict_func,
            num_features=len(self.feature_names)
        )
        
        return exp
    
    def get_feature_importance(self) -> Dict[str, float]:
        """Extract feature importance from model."""
        importance_dict = {}
        
        try:
            if hasattr(self.model, 'feature_importances_'):
                importances = self.model.feature_importances_
            elif hasattr(self.model, 'feature_importance'):
                importances = self.model.feature_importance()
            elif hasattr(self.model, 'get_score'):
                scores = self.model.get_score(importance_type='weight')
                importances = [scores.get(f'f{i}', 0) for i in range(len(self.feature_names))]
            else:
                return {}
            
            importance_dict = dict(zip(self.feature_names, importances))
            importance_dict = dict(sorted(importance_dict.items(), key=lambda x: x[1], reverse=True))
        
        except Exception as e:
            st.error(f"Error extracting feature importance: {e}")
        
        return importance_dict
    
    def plot_feature_importance(self, top_n: int = 15):
        """Plot top feature importances."""
        importance_dict = self.get_feature_importance()
        
        if not importance_dict:
            st.warning("Could not extract feature importance")
            return
        
        top_features = dict(sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)[:top_n])
        
        fig, ax = plt.subplots(figsize=(10, 6))
        features = list(top_features.keys())
        scores = list(top_features.values())
        
        ax.barh(features, scores, color='steelblue')
        ax.set_xlabel('Importance Score')
        ax.set_title(f'Top {top_n} Feature Importances')
        ax.invert_yaxis()
        
        return fig
    
    def plot_shap_waterfall(self, X: pd.DataFrame, instance_idx: int = 0):
        """Plot SHAP waterfall explanation."""
        try:
            shap_values, expected_value = self.explain_prediction_shap(X, instance_idx)
            if shap_values is None:
                st.warning("Could not generate SHAP explanation")
                return None
            
            # Create SHAP explainer object for plotting
            explainer = self.get_shap_explainer()
            fig = shap.plots._waterfall.waterfall_legacy(
                expected_value,
                shap_values[0],
                X.iloc[instance_idx],
                feature_names=self.feature_names
            )
            
            return fig
        except Exception as e:
            st.error(f"Error plotting SHAP waterfall: {e}")
            return None
    
    def plot_shap_summary(self, X: pd.DataFrame, plot_type: str = 'bar'):
        """Plot SHAP summary."""
        try:
            explainer = self.get_shap_explainer()
            if explainer is None:
                st.warning("Could not create SHAP explainer")
                return None
            
            # Sample for efficiency
            sample_size = min(100, len(X))
            X_sample = X.sample(n=sample_size, random_state=42)
            shap_values = explainer.shap_values(X_sample)
            
            if plot_type == 'bar':
                fig = shap.summary_plot(shap_values, X_sample, plot_type="bar", show=False)
            else:
                fig = shap.summary_plot(shap_values, X_sample, show=False)
            
            return fig
        except Exception as e:
            st.error(f"Error plotting SHAP summary: {e}")
            return None


def create_lime_explanation_visual(exp) -> plt.Figure:
    """Convert LIME explanation to matplotlib figure."""
    fig, ax = plt.subplots(figsize=(10, 6))
    exp.show_in_notebook(show_table=False, show_all=False)
    exp_list = exp.as_list()
    
    features = [item[0] for item in exp_list]
    weights = [item[1] for item in exp_list]
    colors = ['green' if w > 0 else 'red' for w in weights]
    
    ax.barh(features, weights, color=colors)
    ax.set_xlabel('Feature Contribution')
    ax.set_title('LIME: Local Feature Importance')
    ax.invert_yaxis()
    
    return fig

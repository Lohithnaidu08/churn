"""
Data preprocessing and transformation utilities.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler, OrdinalEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
import joblib
from typing import Tuple, Optional
import gc


class DataPreprocessor:
    """Handle data preprocessing with caching and pipeline."""
    
    def __init__(self):
        self.ordinal_encoder = None
        self.robust_scaler = None
        self.pipeline = None
        self.num_cols = None
        self.cat_cols = None
    
    def identify_columns(self, df: pd.DataFrame) -> Tuple[list, list]:
        """Identify numerical and categorical columns."""
        num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
        cat_cols = list(set(df.columns) - set(df._get_numeric_data().columns))
        return num_cols, cat_cols
    
    def fit(self, X: pd.DataFrame):
        """Fit the preprocessor on training data."""
        num_cols, cat_cols = self.identify_columns(X)
        self.num_cols = num_cols
        self.cat_cols = cat_cols
        
        # Check for missing values and handle
        X = X.copy()
        
        # Encode categorical
        self.ordinal_encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
        X[cat_cols] = self.ordinal_encoder.fit_transform(X[cat_cols])
        
        # Scale numerical
        self.robust_scaler = RobustScaler()
        X[num_cols] = self.robust_scaler.fit_transform(X[num_cols])
        
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform data using fitted preprocessor."""
        if self.ordinal_encoder is None or self.robust_scaler is None:
            raise ValueError("Preprocessor not fitted. Call fit() first.")
        
        X = X.copy()
        
        # Apply encoding and scaling
        X[self.cat_cols] = self.ordinal_encoder.transform(X[self.cat_cols])
        X[self.num_cols] = self.robust_scaler.transform(X[self.num_cols])
        
        return X
    
    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Fit and transform in one step."""
        self.fit(X)
        return self.transform(X)
    
    def save(self, path: str):
        """Save preprocessor to disk."""
        joblib.dump({
            'ordinal_encoder': self.ordinal_encoder,
            'robust_scaler': self.robust_scaler,
            'num_cols': self.num_cols,
            'cat_cols': self.cat_cols
        }, path)
    
    def load(self, path: str):
        """Load preprocessor from disk."""
        data = joblib.load(path)
        self.ordinal_encoder = data['ordinal_encoder']
        self.robust_scaler = data['robust_scaler']
        self.num_cols = data['num_cols']
        self.cat_cols = data['cat_cols']
        return self


def get_transformed_data(df_train: pd.DataFrame, df_test: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Transform training and test data.
    
    Args:
        df_train: Training dataframe with 'Churn' target
        df_test: Test dataframe with 'Churn' target
    
    Returns:
        Transformed X_test and y_test
    """
    X = df_train.drop("Churn", axis=1)
    y_test = df_test['Churn'].values
    X_test = df_test.drop("Churn", axis=1)
    
    preprocessor = DataPreprocessor()
    preprocessor.fit(X)
    X_test_transformed = preprocessor.transform(X_test)
    
    del X
    gc.collect()
    
    return X_test_transformed, y_test


def handle_missing_values(df: pd.DataFrame, strategy: str = 'mean') -> pd.DataFrame:
    """Handle missing values in dataframe."""
    df = df.copy()
    num_cols = df.select_dtypes(include=[np.number]).columns
    cat_cols = df.select_dtypes(include=['object']).columns
    
    if strategy == 'mean':
        df[num_cols] = df[num_cols].fillna(df[num_cols].mean())
    else:
        df[num_cols] = df[num_cols].fillna(df[num_cols].median())
    
    df[cat_cols] = df[cat_cols].fillna(df[cat_cols].mode()[0])
    
    return df


def handle_outliers(df: pd.DataFrame, method: str = 'iqr', threshold: float = 1.5) -> pd.DataFrame:
    """Detect and handle outliers using IQR or Z-score."""
    df = df.copy()
    num_cols = df.select_dtypes(include=[np.number]).columns
    
    for col in num_cols:
        if method == 'iqr':
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - threshold * IQR
            upper_bound = Q3 + threshold * IQR
            df[col] = df[col].clip(lower_bound, upper_bound)
        elif method == 'zscore':
            from scipy import stats
            z_scores = np.abs(stats.zscore(df[col].dropna()))
            df[col] = df[col][z_scores < threshold]
    
    return df


def balance_classes(X: pd.DataFrame, y: pd.Series, method: str = 'smote') -> Tuple[pd.DataFrame, pd.Series]:
    """Balance imbalanced classes using SMOTE or class weights."""
    if method == 'smote':
        from imblearn.over_sampling import SMOTE
        smote = SMOTE(random_state=42)
        X_balanced, y_balanced = smote.fit_resample(X, y)
        return pd.DataFrame(X_balanced, columns=X.columns), pd.Series(y_balanced)
    
    return X, y

"""
Advanced feature engineering utilities.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from typing import List, Tuple


class FeatureEngineer:
    """Advanced feature engineering for churn prediction."""
    
    @staticmethod
    def create_interaction_features(df: pd.DataFrame, features: List[str]) -> pd.DataFrame:
        """Create interaction features between specified columns."""
        df = df.copy()
        
        for i, feat1 in enumerate(features):
            for feat2 in features[i+1:]:
                if feat1 in df.columns and feat2 in df.columns:
                    try:
                        df[f'{feat1}_x_{feat2}'] = df[feat1] * df[feat2]
                    except:
                        pass
        
        return df
    
    @staticmethod
    def create_polynomial_features(df: pd.DataFrame, numeric_cols: List[str], degree: int = 2) -> pd.DataFrame:
        """Create polynomial features for numeric columns."""
        df = df.copy()
        
        poly = PolynomialFeatures(degree=degree, include_bias=False)
        numeric_data = df[numeric_cols]
        poly_features = poly.fit_transform(numeric_data)
        
        feature_names = poly.get_feature_names_out(numeric_cols)
        poly_df = pd.DataFrame(poly_features, columns=feature_names, index=df.index)
        
        # Drop original features to avoid duplication
        poly_df = poly_df[[col for col in poly_df.columns if col not in numeric_cols]]
        
        return pd.concat([df, poly_df], axis=1)
    
    @staticmethod
    def create_ratio_features(df: pd.DataFrame) -> pd.DataFrame:
        """Create ratio features from related numeric columns."""
        df = df.copy()
        
        # Create meaningful ratios for telecom data
        if 'MonthlyCharges' in df.columns and 'tenure' in df.columns:
            df['charges_per_month_tenure'] = df['MonthlyCharges'] / (df['tenure'] + 1)
        
        if 'TotalCharges' in df.columns and 'MonthlyCharges' in df.columns:
            df['total_monthly_ratio'] = df['TotalCharges'] / (df['MonthlyCharges'] + 1)
        
        if 'TotalCharges' in df.columns and 'tenure' in df.columns:
            df['total_tenure_ratio'] = df['TotalCharges'] / (df['tenure'] + 1)
        
        return df
    
    @staticmethod
    def create_binned_features(df: pd.DataFrame, numeric_cols: List[str], n_bins: int = 3) -> pd.DataFrame:
        """Create binned (categorical) features from numeric columns."""
        df = df.copy()
        
        for col in numeric_cols:
            if col in df.columns:
                df[f'{col}_binned'] = pd.cut(df[col], bins=n_bins, labels=False)
        
        return df
    
    @staticmethod
    def create_rolling_stats(df: pd.DataFrame, window: int = 3) -> pd.DataFrame:
        """Create rolling statistics for time-series-like features."""
        df = df.copy()
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            if col not in ['Churn']:
                df[f'{col}_rolling_mean'] = df[col].rolling(window=window, min_periods=1).mean()
                df[f'{col}_rolling_std'] = df[col].rolling(window=window, min_periods=1).std()
        
        return df.fillna(0)
    
    @staticmethod
    def create_cumulative_stats(df: pd.DataFrame, sort_by: str = 'tenure') -> pd.DataFrame:
        """Create cumulative statistics."""
        df = df.copy()
        
        if sort_by in df.columns:
            df_sorted = df.sort_values(sort_by)
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            
            for col in numeric_cols:
                if col not in ['Churn']:
                    df_sorted[f'{col}_cumsum'] = df_sorted[col].cumsum()
                    df_sorted[f'{col}_cumprod'] = df_sorted[col].cumprod()
        
        return df_sorted if sort_by in df.columns else df
    
    @staticmethod
    def create_statistical_features(df: pd.DataFrame, group_cols: List[str] = None) -> pd.DataFrame:
        """Create statistical aggregate features."""
        df = df.copy()
        
        if group_cols is None:
            group_cols = []
        
        # Filter valid group columns
        group_cols = [col for col in group_cols if col in df.columns]
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        numeric_cols = [col for col in numeric_cols if col not in group_cols]
        
        if group_cols and numeric_cols:
            for col in numeric_cols:
                df[f'{col}_group_mean'] = df.groupby(group_cols)[col].transform('mean')
                df[f'{col}_group_std'] = df.groupby(group_cols)[col].transform('std')
        
        return df.fillna(0)
    
    @staticmethod
    def create_customers_lifetime_value(df: pd.DataFrame) -> pd.DataFrame:
        """Calculate customer lifetime value proxy."""
        df = df.copy()
        
        if 'MonthlyCharges' in df.columns and 'tenure' in df.columns:
            # Simple CLV = Monthly Revenue * Customer Lifetime (in months)
            # Assuming average customer lifetime of 20 years if they stay
            df['clv_proxy'] = df['MonthlyCharges'] * 240
        
        return df
    
    @staticmethod
    def select_features(df: pd.DataFrame, method: str = 'variance', threshold: float = 0.01) -> pd.DataFrame:
        """
        Select important features using different methods.
        
        Args:
            df: Input dataframe
            method: 'variance', 'correlation', or 'mutual_info'
            threshold: Feature importance threshold
        
        Returns:
            Dataframe with selected features
        """
        if method == 'variance':
            from sklearn.feature_selection import VarianceThreshold
            selector = VarianceThreshold(threshold=threshold)
            selected_features = selector.fit_transform(df.select_dtypes(include=[np.number]))
            return pd.DataFrame(selected_features, index=df.index)
        
        elif method == 'correlation':
            # Remove highly correlated features
            corr_matrix = df.corr().abs()
            upper = corr_matrix.where(
                np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
            )
            to_drop = [column for column in upper.columns if any(upper[column] > 0.95)]
            return df.drop(to_drop, axis=1)
        
        elif method == 'mutual_info':
            from sklearn.feature_selection import SelectKBest, mutual_info_classif
            selector = SelectKBest(mutual_info_classif, k='all')
            selector.fit(df, y=np.zeros(len(df)))
            return df
        
        return df


def engineer_all_features(df: pd.DataFrame, include_interactions: bool = True, 
                         include_polynomial: bool = False) -> pd.DataFrame:
    """Apply all feature engineering methods."""
    df = df.copy()
    engineer = FeatureEngineer()
    
    # Create ratio and binned features
    df = engineer.create_ratio_features(df)
    df = engineer.create_binned_features(df, 
                                        numeric_cols=['tenure', 'MonthlyCharges', 'TotalCharges'])
    df = engineer.create_customers_lifetime_value(df)
    
    # Optional advanced features
    if include_interactions:
        df = engineer.create_interaction_features(df, 
                                                 features=['MonthlyCharges', 'tenure', 'TotalCharges'])
    
    if include_polynomial:
        df = engineer.create_polynomial_features(df, 
                                               numeric_cols=['tenure', 'MonthlyCharges'])
    
    return df

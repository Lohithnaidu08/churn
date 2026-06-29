"""
Data quality and validation utilities.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import streamlit as st


class DataValidator:
    """Validate data quality and consistency."""
    
    @staticmethod
    def check_missing_values(df: pd.DataFrame) -> Dict:
        """Check for missing values."""
        missing = df.isnull().sum()
        missing_pct = (missing / len(df)) * 100
        
        result = {
            'total_missing': missing.sum(),
            'missing_by_column': missing[missing > 0].to_dict(),
            'missing_pct_by_column': missing_pct[missing_pct > 0].to_dict()
        }
        
        return result
    
    @staticmethod
    def check_duplicates(df: pd.DataFrame) -> Dict:
        """Check for duplicate rows."""
        duplicates = df.duplicated().sum()
        
        return {
            'total_duplicates': duplicates,
            'duplicate_percentage': (duplicates / len(df)) * 100
        }
    
    @staticmethod
    def check_data_types(df: pd.DataFrame) -> Dict:
        """Check data types consistency."""
        return {
            'data_types': df.dtypes.to_dict(),
            'numeric_columns': df.select_dtypes(include=[np.number]).columns.tolist(),
            'categorical_columns': df.select_dtypes(include=['object']).columns.tolist()
        }
    
    @staticmethod
    def check_outliers(df: pd.DataFrame, method: str = 'iqr') -> Dict:
        """Detect outliers using IQR or Z-score."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        outliers = {}
        
        for col in numeric_cols:
            if method == 'iqr':
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                outlier_count = ((df[col] < lower_bound) | (df[col] > upper_bound)).sum()
            else:  # Z-score
                from scipy import stats
                z_scores = np.abs(stats.zscore(df[col].dropna()))
                outlier_count = (z_scores > 3).sum()
            
            if outlier_count > 0:
                outliers[col] = outlier_count
        
        return {
            'outlier_columns': outliers,
            'total_outliers': sum(outliers.values())
        }
    
    @staticmethod
    def check_class_imbalance(y: pd.Series) -> Dict:
        """Check for class imbalance in target variable."""
        value_counts = y.value_counts()
        percentages = (value_counts / len(y) * 100).to_dict()
        
        return {
            'class_distribution': value_counts.to_dict(),
            'class_percentages': percentages,
            'imbalance_ratio': max(value_counts) / min(value_counts)
        }
    
    @staticmethod
    def check_categorical_cardinality(df: pd.DataFrame) -> Dict:
        """Check cardinality of categorical features."""
        cat_cols = df.select_dtypes(include=['object']).columns
        cardinality = {}
        
        for col in cat_cols:
            unique_count = df[col].nunique()
            cardinality[col] = {
                'unique_values': unique_count,
                'percentage_unique': (unique_count / len(df)) * 100
            }
        
        return cardinality
    
    @staticmethod
    def check_numerical_stats(df: pd.DataFrame) -> pd.DataFrame:
        """Get statistical summary of numerical features."""
        return df.select_dtypes(include=[np.number]).describe().T
    
    @staticmethod
    def validate_feature_ranges(df: pd.DataFrame, expected_ranges: Dict[str, Tuple]) -> Dict:
        """Validate if features are within expected ranges."""
        issues = {}
        
        for col, (min_val, max_val) in expected_ranges.items():
            if col in df.columns:
                out_of_range = ((df[col] < min_val) | (df[col] > max_val)).sum()
                if out_of_range > 0:
                    issues[col] = out_of_range
        
        return issues
    
    @staticmethod
    def generate_report(df: pd.DataFrame, target: str = None) -> Dict:
        """Generate comprehensive data quality report."""
        validator = DataValidator()
        
        report = {
            'shape': df.shape,
            'memory_usage_mb': df.memory_usage(deep=True).sum() / 1024 ** 2,
            'missing_values': validator.check_missing_values(df),
            'duplicates': validator.check_duplicates(df),
            'data_types': validator.check_data_types(df),
            'outliers': validator.check_outliers(df),
            'categorical_cardinality': validator.check_categorical_cardinality(df),
            'numerical_stats': validator.check_numerical_stats(df).to_dict()
        }
        
        if target and target in df.columns:
            report['target_class_balance'] = validator.check_class_imbalance(df[target])
        
        return report


def display_data_quality_report(df: pd.DataFrame, target: str = None):
    """Display data quality report in Streamlit."""
    validator = DataValidator()
    report = validator.generate_report(df, target)
    
    st.subheader("📊 Data Quality Report")
    
    # Dataset Info
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Total Rows", report['shape'][0])
    with col2:
        st.metric("Total Columns", report['shape'][1])
    
    # Missing Values
    if report['missing_values']['total_missing'] > 0:
        st.warning(f"⚠️ Missing Values: {report['missing_values']['total_missing']} found")
        st.write(report['missing_values']['missing_by_column'])
    else:
        st.success("✅ No missing values")
    
    # Duplicates
    if report['duplicates']['total_duplicates'] > 0:
        st.warning(f"⚠️ Duplicates: {report['duplicates']['total_duplicates']} rows")
    else:
        st.success("✅ No duplicate rows")
    
    # Outliers
    if report['outliers']['total_outliers'] > 0:
        st.warning(f"⚠️ Outliers: {report['outliers']['total_outliers']} detected")
        st.write(report['outliers']['outlier_columns'])
    else:
        st.success("✅ No significant outliers")
    
    # Numerical Statistics
    st.subheader("Numerical Features Statistics")
    st.dataframe(pd.DataFrame(report['numerical_stats']).T)
    
    # Class Balance
    if 'target_class_balance' in report:
        st.subheader("Target Variable Balance")
        balance = report['target_class_balance']
        st.write(f"Imbalance Ratio: {balance['imbalance_ratio']:.2f}x")
        st.bar_chart(pd.Series(balance['class_percentages']))


def create_data_quality_dashboard(df: pd.DataFrame):
    """Create interactive data quality dashboard."""
    st.title("🔍 Data Quality Dashboard")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Rows", df.shape[0])
    with col2:
        st.metric("Columns", df.shape[1])
    with col3:
        st.metric("Missing Values", df.isnull().sum().sum())
    
    # Tabs for different checks
    tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Missing Data", "Outliers", "Distributions"])
    
    validator = DataValidator()
    
    with tab1:
        report = validator.generate_report(df)
        st.json({k: v for k, v in report.items() if k != 'numerical_stats'})
    
    with tab2:
        missing = validator.check_missing_values(df)
        if missing['missing_by_column']:
            st.bar_chart(pd.Series(missing['missing_by_column']))
        else:
            st.success("No missing values found")
    
    with tab3:
        outliers = validator.check_outliers(df)
        st.write(f"Total Outliers: {outliers['total_outliers']}")
        if outliers['outlier_columns']:
            st.bar_chart(pd.Series(outliers['outlier_columns']))
    
    with tab4:
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        selected_col = st.selectbox("Select feature to analyze", numeric_cols)
        st.histogram(df[selected_col], bins=30)

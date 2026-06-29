"""
Unit tests for utility modules.
"""

import pytest
import pandas as pd
import numpy as np
from sklearn.datasets import make_classification

from utils.preprocessing import DataPreprocessor, handle_missing_values
from utils.data_validation import DataValidator


class TestDataPreprocessor:
    """Test DataPreprocessor class."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample data for testing."""
        df = pd.DataFrame({
            'tenure': [12, 24, 6, 36],
            'MonthlyCharges': [65.5, 55.0, 70.0, 45.0],
            'TotalCharges': [1200, 2640, 350, 3600],
            'category': ['A', 'B', 'A', 'C']
        })
        return df
    
    def test_initialization(self):
        """Test preprocessor initialization."""
        preprocessor = DataPreprocessor()
        assert preprocessor.ordinal_encoder is None
        assert preprocessor.robust_scaler is None
    
    def test_fit_and_transform(self, sample_data):
        """Test fitting and transforming data."""
        preprocessor = DataPreprocessor()
        preprocessor.fit(sample_data.drop('category', axis=1))
        
        transformed = preprocessor.transform(sample_data.drop('category', axis=1))
        
        assert transformed.shape == sample_data.drop('category', axis=1).shape
        assert not transformed.isnull().any().any()
    
    def test_column_identification(self, sample_data):
        """Test numerical and categorical column identification."""
        preprocessor = DataPreprocessor()
        num_cols, cat_cols = preprocessor.identify_columns(sample_data)
        
        assert 'tenure' in num_cols
        assert 'category' in cat_cols


class TestDataValidator:
    """Test DataValidator class."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample data for testing."""
        df = pd.DataFrame({
            'value1': [1, 2, 3, 4, 5],
            'value2': [1.1, 2.2, 3.3, 4.4, 5.5],
            'category': ['A', 'B', 'A', 'C', 'B']
        })
        return df
    
    def test_check_duplicates(self, sample_data):
        """Test duplicate detection."""
        validator = DataValidator()
        result = validator.check_duplicates(sample_data)
        
        assert 'total_duplicates' in result
        assert result['total_duplicates'] == 0
    
    def test_check_data_types(self, sample_data):
        """Test data type checking."""
        validator = DataValidator()
        result = validator.check_data_types(sample_data)
        
        assert 'data_types' in result
        assert 'numeric_columns' in result
        assert 'categorical_columns' in result
    
    def test_missing_values(self):
        """Test missing value detection."""
        df = pd.DataFrame({
            'col1': [1, 2, np.nan, 4],
            'col2': ['A', 'B', 'C', 'D']
        })
        
        validator = DataValidator()
        result = validator.check_missing_values(df)
        
        assert result['total_missing'] == 1


class TestHandleMissingValues:
    """Test missing value handling."""
    
    def test_mean_strategy(self):
        """Test mean imputation."""
        df = pd.DataFrame({
            'num': [1, 2, np.nan, 4],
            'cat': ['A', 'B', 'C', 'D']
        })
        
        result = handle_missing_values(df, strategy='mean')
        
        assert not result.isnull().any().any()
        assert result['num'].iloc[2] == 2.33  # Mean of [1, 2, 4]


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

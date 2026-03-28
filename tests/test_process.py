"""
Unit tests for data processing module
"""

import unittest
import pandas as pd
import numpy as np
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.process import clean_data, create_features, encode_features


class TestDataProcessing(unittest.TestCase):
    
    def setUp(self):
        """Set up test data"""
        self.sample_data = pd.DataFrame({
            'customerID': ['A123', 'B456'],
            'gender': ['Female', 'Male'],
            'SeniorCitizen': [0.0, 1.0],
            'Partner': ['Yes', 'No'],
            'Dependents': ['No', 'Yes'],
            'tenure': [1.0, 34.0],
            'PhoneService': ['No', 'Yes'],
            'MultipleLines': ['No phone service', 'No'],
            'InternetService': ['DSL', 'Fiber optic'],
            'OnlineSecurity': ['No', 'Yes'],
            'OnlineBackup': ['Yes', 'No'],
            'DeviceProtection': ['No', 'Yes'],
            'TechSupport': ['No', 'No'],
            'StreamingTV': ['No', 'No'],
            'StreamingMovies': ['No', 'No'],
            'Contract': ['Month-to-month', 'One year'],
            'PaperlessBilling': ['Yes', 'No'],
            'PaymentMethod': ['Electronic check', 'Mailed check'],
            'MonthlyCharges': [29.85, 56.95],
            'TotalCharges': ['29.85', '1889.5'],
            'Churn': ['No', 'No']
        })
    
    def test_clean_data(self):
        """Test data cleaning function"""
        df_clean = clean_data(self.sample_data)
        
        # Check that customerID is removed
        self.assertNotIn('customerID', df_clean.columns)
        
        # Check that TotalCharges is numeric
        self.assertTrue(pd.api.types.is_numeric_dtype(df_clean['TotalCharges']))
        
        # Check that tenure is integer
        self.assertTrue(pd.api.types.is_integer_dtype(df_clean['tenure']))
        
        # Check that SeniorCitizen is categorical
        self.assertTrue(pd.api.types.is_categorical_dtype(df_clean['SeniorCitizen']))
        
        # Check that Churn_Binary is created
        self.assertIn('Churn_Binary', df_clean.columns)
    
    def test_create_features(self):
        """Test feature engineering function"""
        df_clean = clean_data(self.sample_data)
        df_feat = create_features(df_clean)
        
        # Check new features are created
        self.assertIn('tenure_group', df_feat.columns)
        self.assertIn('avg_monthly_charge', df_feat.columns)
        self.assertIn('value_tier', df_feat.columns)
        self.assertIn('services_count', df_feat.columns)
        self.assertIn('has_support', df_feat.columns)
    
    def test_encode_features(self):
        """Test feature encoding function"""
        df_clean = clean_data(self.sample_data)
        df_feat = create_features(df_clean)
        
        cat_cols = df_feat.select_dtypes(include=['object', 'category']).columns.tolist()
        df_encoded, encoders = encode_features(df_feat, cat_cols)
        
        # Check that categorical columns are encoded
        for col in cat_cols:
            if col in df_encoded.columns:
                self.assertTrue(pd.api.types.is_numeric_dtype(df_encoded[col]))


if __name__ == '__main__':
    unittest.main()
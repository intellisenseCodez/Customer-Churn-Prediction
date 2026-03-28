"""
Unit tests for model training module
"""

import unittest
import pandas as pd
import numpy as np
import sys
import os
from sklearn.ensemble import RandomForestClassifier

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.train_model import train_models, compare_models


class TestModelTraining(unittest.TestCase):
    
    def setUp(self):
        """Set up test data"""
        np.random.seed(42)
        self.X_train = np.random.randn(100, 5)
        self.X_test = np.random.randn(50, 5)
        self.y_train = np.random.randint(0, 2, 100)
        self.y_test = np.random.randint(0, 2, 50)
        self.feature_names = ['feature1', 'feature2', 'feature3', 'feature4', 'feature5']
    
    def test_train_models(self):
        """Test model training function"""
        results = train_models(self.X_train, self.y_train, self.X_test, self.y_test)
        
        # Check that all models are trained
        expected_models = ['Logistic Regression', 'Random Forest', 'Gradient Boosting', 'KNN', 'SVM']
        for model_name in expected_models:
            self.assertIn(model_name, results)
        
        # Check that metrics are computed
        for result in results.values():
            self.assertIn('accuracy', result)
            self.assertIn('precision', result)
            self.assertIn('recall', result)
            self.assertIn('f1', result)
            self.assertIn('roc_auc', result)
    
    def test_compare_models(self):
        """Test model comparison function"""
        results = train_models(self.X_train, self.y_train, self.X_test, self.y_test)
        comparison = compare_models(results)
        
        # Check that comparison dataframe is created
        self.assertIsInstance(comparison, pd.DataFrame)
        self.assertEqual(len(comparison), 5)  # 5 models
        self.assertIn('ROC-AUC', comparison.columns)


if __name__ == '__main__':
    unittest.main()
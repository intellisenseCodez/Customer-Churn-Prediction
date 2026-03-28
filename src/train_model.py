"""
Model Training Module for Customer Churn Analysis
"""

import os
import numpy as np
import pandas as pd
import pickle
import yaml
import logging
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, roc_auc_score, confusion_matrix, 
                             classification_report, roc_curve)
from sklearn.model_selection import cross_val_score, GridSearchCV
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))



def load_config(config_path=os.path.join(base_dir, 'config', 'main.yml')):
    """Load configuration from YAML file"""
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    except FileNotFoundError:
        logger.warning(f"Config file not found at {config_path}, using defaults")
        return {
            'model': {'random_state': 42},
            'model': {'hyperparameters': {
                'random_forest': {
                    'n_estimators': [100, 200],
                    'max_depth': [10, 15],
                    'min_samples_split': [2, 5]
                }
            }}
        }


def load_processed_data(filepath=None):
    """Load processed data"""
    if filepath is None:
        filepath = os.path.join(base_dir, 'data', 'processed', 'processed_data.pkl')
    
    with open(filepath, 'rb') as f:
        data = pickle.load(f)
    logger.info(f"Loaded processed data from {filepath}")
    return data


def train_models(X_train, y_train, X_test, y_test, config=None):
    """Train and evaluate multiple models"""
    if config is None:

        config = load_config()
    
    models = {
        'Logistic Regression': LogisticRegression(
            max_iter=1000, 
            random_state=config['model']['random_state']
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=100, 
            random_state=config['model']['random_state'],
            n_jobs=-1
        ),
        'Gradient Boosting': GradientBoostingClassifier(
            n_estimators=100, 
            random_state=config['model']['random_state']
        ),
        'KNN': KNeighborsClassifier(n_neighbors=5),
        'SVM': SVC(probability=True, random_state=config['model']['random_state'])
    }
    
    results = {}
    
    logger.info("="*70)
    logger.info("MODEL TRAINING AND EVALUATION")
    logger.info("="*70)
    
    for name, model in models.items():
        logger.info(f"\nTraining: {name}")
        
        # Train
        model.fit(X_train, y_train)
        
        # Predict
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        
        # Cross-validation
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='roc_auc')
        
        results[name] = {
            'model': model,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'roc_auc': roc_auc,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba
        }
        
        logger.info(f"Accuracy: {accuracy:.4f}")
        logger.info(f"Precision: {precision:.4f}")
        logger.info(f"Recall: {recall:.4f}")
        logger.info(f"F1-Score: {f1:.4f}")
        logger.info(f"ROC-AUC: {roc_auc:.4f}")
        logger.info(f"CV ROC-AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    
    return results


def compare_models(results):
    """Compare model performance"""
    comparison = pd.DataFrame({
        name: {
            'Accuracy': results[name]['accuracy'],
            'Precision': results[name]['precision'],
            'Recall': results[name]['recall'],
            'F1-Score': results[name]['f1'],
            'ROC-AUC': results[name]['roc_auc'],
            'CV_Mean': results[name]['cv_mean'],
            'CV_Std': results[name]['cv_std']
        }
        for name in results.keys()
    }).T
    
    comparison = comparison.sort_values('ROC-AUC', ascending=False)
    
    logger.info("\n" + "="*70)
    logger.info("MODEL COMPARISON SUMMARY")
    logger.info("="*70)
    print(comparison.round(4))
    
    return comparison


def plot_model_comparison(comparison, save_path='docs/model_comparison.png'):
    """Plot model comparison bar charts"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
    
    # Bar plot
    comparison[metrics].plot(kind='bar', ax=axes[0], colormap='viridis')
    axes[0].set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Model')
    axes[0].set_ylabel('Score')
    axes[0].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    axes[0].set_ylim(0, 1)
    axes[0].grid(axis='y', alpha=0.3)
    axes[0].tick_params(axis='x', rotation=45)
    
    # ROC-AUC bar plot
    colors = ['#e74c3c' if i == 0 else '#3498db' for i in range(len(comparison))]
    axes[1].barh(comparison.index, comparison['ROC-AUC'], color=colors)
    axes[1].set_title('ROC-AUC Score by Model', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('ROC-AUC Score')
    axes[1].axvline(x=0.8, color='green', linestyle='--', alpha=0.7, label='Good threshold')
    axes[1].axvline(x=0.7, color='orange', linestyle='--', alpha=0.7, label='Acceptable threshold')
    axes[1].legend()
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    logger.info(f"Saved model comparison plot to {save_path}")


def plot_roc_curves(results, y_test=None, save_path='docs/roc_curves.png'):
    """Plot ROC curves for all models"""
    plt.figure(figsize=(10, 8))
    
    for name, result in results.items():
        # If y_test not provided, we need to have it in results or handle differently
        if y_test is not None:
            fpr, tpr, _ = roc_curve(y_test, result['y_pred_proba'])
            plt.plot(fpr, tpr, label=f'{name} (AUC = {result["roc_auc"]:.3f})')
        else:
            # Use the y_test from the results if available
            logger.warning("y_test not provided for ROC curve plotting")
    
    plt.plot([0, 1], [0, 1], 'k--', label='Random')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves - Model Comparison', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    logger.info(f"Saved ROC curves to {save_path}")


def tune_random_forest(X_train, y_train, config=None):
    """Hyperparameter tuning for Random Forest"""
    if config is None:
        config = load_config()
    
    logger.info("\n" + "="*70)
    logger.info("RANDOM FOREST HYPERPARAMETER TUNING")
    logger.info("="*70)
    
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [5, 10, 15, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'class_weight': ['balanced', None]
    }
    
    rf = RandomForestClassifier(random_state=config['model']['random_state'], n_jobs=-1)
    
    grid_search = GridSearchCV(
        rf, param_grid, cv=5, scoring='roc_auc', n_jobs=-1, verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    
    logger.info(f"\nBest Parameters: {grid_search.best_params_}")
    logger.info(f"Best CV ROC-AUC: {grid_search.best_score_:.4f}")
    
    return grid_search.best_estimator_


def plot_confusion_matrix(y_test, y_pred, model_name, save_path='docs/confusion_matrix.png'):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['No Churn', 'Churn'],
                yticklabels=['No Churn', 'Churn'])
    plt.title(f'Confusion Matrix - {model_name}', fontsize=14, fontweight='bold')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    logger.info(f"Saved confusion matrix to {save_path}")


def tune_model(X_train, y_train, model_name='random_forest', config=None):
    """Hyperparameter tuning for selected model"""
    if config is None:
        config = load_config()
    
    logger.info(f"\nTuning {model_name} hyperparameters")
    
    if model_name == 'random_forest':
        model = RandomForestClassifier(random_state=config['model']['random_state'], n_jobs=-1)
        param_grid = config['model']['hyperparameters']['random_forest']
    elif model_name == 'gradient_boosting':
        model = GradientBoostingClassifier(random_state=config['model']['random_state'])
        param_grid = config['model']['hyperparameters']['gradient_boosting']
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    grid_search = GridSearchCV(
        model, param_grid, cv=5, scoring='roc_auc', n_jobs=-1, verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    
    logger.info(f"\nBest Parameters: {grid_search.best_params_}")
    logger.info(f"Best CV ROC-AUC: {grid_search.best_score_:.4f}")
    
    return grid_search.best_estimator_


def save_model(model, filepath='models/best_model.pkl'):
    """Save trained model"""
    with open(filepath, 'wb') as f:
        pickle.dump(model, f)
    logger.info(f"Saved model to {filepath}")


def load_model(filepath='models/best_model.pkl'):
    """Load trained model"""
    with open(filepath, 'rb') as f:
        model = pickle.load(f)
    logger.info(f"Loaded model from {filepath}")
    return model


def get_feature_importance(model, feature_names, top_n=10):
    """Extract and return feature importance"""
    if hasattr(model, 'feature_importances_'):
        importance = pd.DataFrame({
            'feature': feature_names,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        logger.info("\n" + "="*70)
        logger.info(f"TOP {top_n} FEATURE IMPORTANCE")
        logger.info("="*70)
        for i, row in importance.head(top_n).iterrows():
            logger.info(f"{i+1}. {row['feature']}: {row['importance']:.4f}")
        
        return importance
    else:
        logger.warning("Model does not have feature_importances_ attribute")
        return None


def plot_feature_importance(importance, top_n=10, save_path='docs/feature_importance.png'):
    """Plot feature importance"""
    plt.figure(figsize=(10, 8))
    colors = plt.cm.RdYlGn_r(importance['importance'].values[:top_n])
    plt.barh(importance['feature'][:top_n][::-1], importance['importance'][:top_n][::-1], color=colors)
    plt.xlabel('Importance')
    plt.title(f'Top {top_n} Most Important Features for Churn Prediction', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    logger.info(f"Saved feature importance plot to {save_path}")


if __name__ == "__main__":
    # Load data
    data = load_processed_data()
    X_train = data['X_train']
    X_test = data['X_test']
    y_train = data['y_train']
    y_test = data['y_test']
    features = data['features']
    
    # Train models
    results = train_models(X_train, y_train, X_test, y_test)
    
    # Compare models
    comparison = compare_models(results)
    
    # Plot comparison
    plot_model_comparison(comparison)
    
    # Plot ROC curves
    plot_roc_curves(results, y_test)
    
    # Get best model
    best_model_name = comparison.index[0]
    best_model = results[best_model_name]['model']
    best_y_pred = results[best_model_name]['y_pred']
    
    print(f"\nBest Model: {best_model_name}")
    print(f"Best Model ROC-AUC: {results[best_model_name]['roc_auc']:.4f}")
    
    # Plot confusion matrix for best model
    plot_confusion_matrix(y_test, best_y_pred, best_model_name)
    
    # Tune best model
    if best_model_name == 'Random Forest':
        tuned_model = tune_random_forest(X_train, y_train)
    elif best_model_name == 'Gradient Boosting':
        tuned_model = tune_model(X_train, y_train, 'gradient_boosting')
    else:
        tuned_model = best_model
    
    # Save best model
    save_model(tuned_model)
    
    # Feature importance
    importance = get_feature_importance(tuned_model, features)
    if importance is not None:
        plot_feature_importance(importance)
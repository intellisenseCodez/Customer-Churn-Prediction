"""
Model Evaluation Module for Customer Churn Analysis
"""

import numpy as np
import pandas as pd
import json
import pickle
import yaml
import logging
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, roc_auc_score, confusion_matrix, 
                             classification_report, roc_curve, precision_recall_curve)
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_config(config_path='config/main.yaml'):
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def load_model(filepath='models/best_model.pkl'):
    """Load trained model"""
    with open(filepath, 'rb') as f:
        model = pickle.load(f)
    logger.info(f"Loaded model from {filepath}")
    return model


def load_processed_data(filepath='data/processed/processed_data.pkl'):
    """Load processed data"""
    with open(filepath, 'rb') as f:
        data = pickle.load(f)
    logger.info(f"Loaded processed data from {filepath}")
    return data


def evaluate_model(model, X_test, y_test):
    """Evaluate model performance"""
    logger.info("Evaluating model performance")
    
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1_score': f1_score(y_test, y_pred),
        'roc_auc': roc_auc_score(y_test, y_pred_proba)
    }
    
    logger.info("\n" + "="*50)
    logger.info("EVALUATION METRICS")
    logger.info("="*50)
    for metric, value in metrics.items():
        logger.info(f"{metric}: {value:.4f}")
    
    # Classification report
    logger.info("\n" + "="*50)
    logger.info("CLASSIFICATION REPORT")
    logger.info("="*50)
    logger.info("\n" + classification_report(y_test, y_pred, 
                                            target_names=['No Churn', 'Churn']))
    
    return metrics, y_pred, y_pred_proba


def plot_confusion_matrix(y_test, y_pred, save_path='docs/confusion_matrix.png'):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['No Churn', 'Churn'],
                yticklabels=['No Churn', 'Churn'])
    plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    logger.info(f"Saved confusion matrix to {save_path}")


def plot_roc_curve(y_test, y_pred_proba, save_path='docs/roc_curve.png'):
    """Plot ROC curve"""
    fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve', fontsize=14, fontweight='bold')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    logger.info(f"Saved ROC curve to {save_path}")


def plot_precision_recall_curve(y_test, y_pred_proba, save_path='docs/precision_recall_curve.png'):
    """Plot precision-recall curve"""
    precision, recall, thresholds = precision_recall_curve(y_test, y_pred_proba)
    
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color='green', lw=2)
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve', fontsize=14, fontweight='bold')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    logger.info(f"Saved precision-recall curve to {save_path}")


def save_metrics(metrics, filepath='evaluation_metrics.json'):
    """Save evaluation metrics to JSON"""
    with open(filepath, 'w') as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Saved metrics to {filepath}")


def save_roc_data(y_test, y_pred_proba, filepath='roc_curve.json'):
    """Save ROC curve data to JSON"""
    fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
    roc_data = {
        'fpr': fpr.tolist(),
        'tpr': tpr.tolist(),
        'thresholds': thresholds.tolist(),
        'roc_auc': roc_auc_score(y_test, y_pred_proba)
    }
    with open(filepath, 'w') as f:
        json.dump(roc_data, f, indent=2)
    logger.info(f"Saved ROC data to {filepath}")


def find_optimal_threshold(y_test, y_pred_proba):
    """Find optimal threshold for business decision"""
    thresholds = np.linspace(0, 1, 100)
    best_f1 = 0
    best_threshold = 0.5
    
    for threshold in thresholds:
        y_pred = (y_pred_proba >= threshold).astype(int)
        f1 = f1_score(y_test, y_pred)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    
    logger.info(f"\nOptimal threshold: {best_threshold:.3f} (F1 score: {best_f1:.4f})")
    return best_threshold, best_f1


def analyze_thresholds(y_test, y_pred_proba):
    """Analyze different thresholds for business decisions"""
    thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]
    
    results = []
    for threshold in thresholds:
        y_pred = (y_pred_proba >= threshold).astype(int)
        results.append({
            'threshold': threshold,
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred)
        })
    
    df_results = pd.DataFrame(results)
    logger.info("\n" + "="*60)
    logger.info("THRESHOLD ANALYSIS")
    logger.info("="*60)
    logger.info(df_results.to_string(index=False))
    
    return df_results


if __name__ == "__main__":
    # Load data and model
    data = load_processed_data()
    model = load_model()
    
    X_test = data['X_test']
    y_test = data['y_test']
    
    # Evaluate model
    metrics, y_pred, y_pred_proba = evaluate_model(model, X_test, y_test)
    
    # Save metrics
    save_metrics(metrics)
    
    # Plot evaluation charts
    plot_confusion_matrix(y_test, y_pred)
    plot_roc_curve(y_test, y_pred_proba)
    plot_precision_recall_curve(y_test, y_pred_proba)
    
    # Save ROC data
    save_roc_data(y_test, y_pred_proba)
    
    # Find optimal threshold
    optimal_threshold, best_f1 = find_optimal_threshold(y_test, y_pred_proba)
    
    # Analyze thresholds
    threshold_analysis = analyze_thresholds(y_test, y_pred_proba)
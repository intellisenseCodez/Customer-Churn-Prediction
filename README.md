# Customer Churn Prediction using Machine Learning

This project focuses on predicting customer churn using a dataset from a telecommunications company. The goal is to identify customers who are likely to stop using the service and understand the business factors behind churn, enabling proactive retention strategies.

---

## 🧠 Objective

The main objective of this project is to:

- Analyze customer data to discover patterns and churn drivers
- Build machine learning models to predict churn
- Compare models to select the best performing one
- Translate insights into actionable business recommendations

---

## 📊 Dataset

**Source:** Telco Customer Churn Dataset (IBM Sample Datasets / Kaggle)

| Attribute | Value |
|-----------|-------|
| **Rows** | 7,043 customers |
| **Columns** | 21 features |
| **Target** | Churn (Yes/No) |


### Model Development Process

1. **Data Preprocessing**
   - Handled missing values in TotalCharges
   - Converted data types for consistency
   - Created binary target variable (Churn_Binary)

2. **Feature Engineering**
   - Tenure groups (0-1 year, 1-2 years, 2-4 years, 4-5 years, 5+ years)
   - Services count (number of active subscriptions)
   - Average monthly charge calculation
   - Support system indicator (senior with partner)

3. **Model Training**
   - Train-test split (80/20 with stratification)
   - Label encoding for categorical features
   - Standard scaling for numerical features
   - 5-fold cross-validation for robust evaluation

4. **Model Evaluation**
   - Accuracy, precision, recall, F1-score
   - ROC-AUC curves
   - Confusion matrix analysis

---

## 📈 Visualizations

All visualizations used for EDA and model comparison are saved in the `docs/` folder:

| File | Description |
|------|-------------|
| `churn_distribution.png` | Pie chart showing overall churn rate |
| `tenure_analysis.png` | Tenure distribution by churn status |
| `contract_billing_analysis.png` | Contract type and payment method analysis |
| `service_analysis.png` | Service subscriptions vs churn |
| `correlation_analysis.png` | Feature correlation heatmap |
| `model_comparison.png` | Model performance comparison |
| `roc_curves.png` | ROC curves for all models |
| `feature_importance.png` | Top 15 most important features |


## 🛠️ Technologies Used

### Core Technologies
| Technology | Purpose |
|------------|---------|
| **Python 3.8+** | Programming language |
| **Pandas, NumPy** | Data cleaning and processing |
| **Seaborn, Matplotlib** | Data visualization |
| **Scikit-learn** | Machine learning models |
| **Jupyter Notebook** | Interactive development |

### Additional Tools
| Tool | Purpose |
|------|---------|
| **PyYAML** | Configuration management |
| **Pickle** | Model serialization |
| **Pytest** | Unit testing |

---



---

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- Git (optional)

### Installation

```bash
# Clone the repository (if using Git)
git clone <repository-url>
cd my-ds

# Install dependencies using pip
pip install -r requirements.txt
```
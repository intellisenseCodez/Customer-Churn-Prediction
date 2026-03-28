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

---

## 🧠 Business Insights

This project doesn't just build a predictive model — it translates data into business value:

| Insight | Business Impact |
|---------|----------------|
| **~27% of customers churn** | Serious revenue leakage requiring immediate attention |
| **Month-to-month contracts: 42.7% churn** | 4.7x higher than 2-year contracts (9.1%) |
| **Short-tenure users (<12 months): 45.6% churn** | Critical retention window in first year |
| **Electronic check users: 45.2% churn** | 3x higher than auto-pay users (15.4%) |
| **Fiber optic customers: 41.9% churn** | Service quality concerns need addressing |
| **No online security: 41.3% churn** | 26% improvement with security services |



## 💼 Business Recommendations

| Strategy | Explanation | Expected Impact |
|----------|-------------|-----------------|
| **🎯 Target short-tenure users** | Offer onboarding perks, welcome incentives, and early engagement programs | 15-20% reduction in early churn |
| **📄 Encourage long-term contracts** | Provide 10-15% discounts to switch from month-to-month to annual contracts | 30% reduction in month-to-month churn |
| **💳 Avoid churn-prone payment methods** | Implement auto-pay incentives ($5-10/month discount) to convert electronic check users | 25% conversion rate, 40% lower churn |
| **🔒 Bundle security services** | Package Online Security + Tech Support at discounted rates | 25% reduction for customers without security |
| **📢 Use model predictions** | Export churn scores weekly to customer support and marketing teams | Proactive, targeted retention campaigns |
| **🏆 Implement loyalty program** | Rewards at 12, 24, 36-month milestones | 15-25% improvement in long-term retention |

---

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
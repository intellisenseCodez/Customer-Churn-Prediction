import pandas as pd
import numpy as np
import pickle
import yaml
import logging
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_config(config_path='config/main.yaml'):
    """Load configuration from YAML file"""
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    except FileNotFoundError:
        logger.warning(f"Config file not found at {config_path}, using defaults")
        return {}


def load_data(filepath):
    """Load customer churn dataset"""
    logger.info(f"Loading data from {filepath}")
    df = pd.read_excel(filepath, sheet_name='Sheet1')
    logger.info(f"Loaded {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def inspect_data(df):
    """Perform initial data inspection"""
    logger.info("Performing data inspection")
    
    report = {
        'shape': df.shape,
        'columns': df.columns.tolist(),
        'dtypes': df.dtypes.to_dict(),
        'missing': df.isnull().sum().to_dict(),
        'missing_pct': (df.isnull().sum() / len(df) * 100).to_dict(),
        'churn_rate': (df['Churn'] == 'Yes').mean()
    }
    
    logger.info(f"Dataset shape: {report['shape']}")
    logger.info(f"Churn rate: {report['churn_rate']:.2%}")
    
    return report


def clean_data(df):
    """Clean the dataset"""
    logger.info("Cleaning data")
    df_clean = df.copy()
    
    # Remove customerID
    if 'customerID' in df_clean.columns:
        df_clean = df_clean.drop('customerID', axis=1)
        logger.info("Removed customerID column")
    
    # Convert TotalCharges to numeric
    df_clean['TotalCharges'] = pd.to_numeric(df_clean['TotalCharges'], errors='coerce')
    
    # Handle missing TotalCharges
    missing_total = df_clean['TotalCharges'].isnull().sum()
    if missing_total > 0:
        df_clean['TotalCharges'].fillna(df_clean['MonthlyCharges'], inplace=True)
        logger.info(f"Filled {missing_total} missing TotalCharges values")
    
    # Convert types
    df_clean['SeniorCitizen'] = df_clean['SeniorCitizen'].astype(int).astype('category')
    df_clean['tenure'] = df_clean['tenure'].astype(int)
    
    # Create binary target
    df_clean['Churn_Binary'] = df_clean['Churn'].map({'Yes': 1, 'No': 0})
    
    logger.info("Data cleaning completed")
    return df_clean


def create_features(df):
    """Create engineered features"""
    logger.info("Creating engineered features")
    df_feat = df.copy()
    
    # Tenure groups
    df_feat['tenure_group'] = pd.cut(
        df_feat['tenure'], 
        bins=[0, 12, 24, 48, 60, 100], 
        labels=['0-1 year', '1-2 years', '2-4 years', '4-5 years', '5+ years']
    )
    
    # Average monthly charge
    df_feat['avg_monthly_charge'] = df_feat['TotalCharges'] / (df_feat['tenure'] + 1)
    
    # Value tier
    try:
        df_feat['value_tier'] = pd.qcut(
            df_feat['MonthlyCharges'], 
            q=3, 
            labels=['Low', 'Medium', 'High']
        )
    except:
        df_feat['value_tier'] = pd.cut(
            df_feat['MonthlyCharges'], 
            bins=3, 
            labels=['Low', 'Medium', 'High']
        )
    
    # Count of services
    services_cols = ['PhoneService', 'MultipleLines', 'InternetService', 
                     'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
                     'TechSupport', 'StreamingTV', 'StreamingMovies']
    
    df_feat['services_count'] = df_feat[services_cols].apply(
        lambda x: sum(1 for val in x if val not in ['No', 'No internet service']), axis=1
    )
    
    # Support system indicator
    df_feat['has_support'] = ((df_feat['SeniorCitizen'] == 1) & 
                               (df_feat['Partner'] == 'Yes')).astype(int)
    
    logger.info(f"Created {len([c for c in df_feat.columns if c not in df.columns])} new features")
    return df_feat


def encode_features(df, categorical_cols):
    """Encode categorical features"""
    logger.info("Encoding categorical features")
    df_encoded = df.copy()
    encoders = {}
    
    for col in categorical_cols:
        if col in df_encoded.columns:
            le = LabelEncoder()
            df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
            encoders[col] = dict(zip(le.classes_, le.transform(le.classes_).tolist()))
    
    logger.info(f"Encoded {len(encoders)} categorical columns")
    return df_encoded, encoders


def prepare_model_data(df, target='Churn_Binary', test_size=0.2, random_state=42):
    """Prepare data for modeling"""
    logger.info("Preparing data for modeling")
    
    # Identify numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    # Remove target from features
    feature_cols = [col for col in numeric_cols if col != target]
    
    # Prepare features and target
    X = df[feature_cols].copy()
    y = df[target]
    
    # Handle missing values
    imputer = SimpleImputer(strategy='median')
    X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=feature_cols)
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X_imputed), columns=feature_cols)
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    logger.info(f"Training set: {X_train.shape[0]} samples")
    logger.info(f"Test set: {X_test.shape[0]} samples")
    
    return X_train, X_test, y_train, y_test, feature_cols, scaler, imputer


def save_processed_data(data, filepath='data/processed/processed_data.pkl'):
    """Save processed data to pickle file"""
    with open(filepath, 'wb') as f:
        pickle.dump(data, f)
    logger.info(f"Saved processed data to {filepath}")


def load_processed_data(filepath='data/processed/processed_data.pkl'):
    """Load processed data from pickle file"""
    with open(filepath, 'rb') as f:
        data = pickle.load(f)
    logger.info(f"Loaded processed data from {filepath}")
    return data


def get_processed_data(filepath='data/raw/customer_churn.xlsx', save=True):
    """Complete data processing pipeline"""
    logger.info("="*60)
    logger.info("STARTING DATA PROCESSING PIPELINE")
    logger.info("="*60)
    
    # Load data
    df_raw = load_data(filepath)
    
    # Inspect data
    inspect_data(df_raw)
    
    # Clean data
    df_clean = clean_data(df_raw)
    
    # Create features
    df_feat = create_features(df_clean)
    
    # Identify categorical columns
    cat_cols = df_feat.select_dtypes(include=['object', 'category']).columns.tolist()
    
    # Encode features
    df_encoded, encoders = encode_features(df_feat, cat_cols)
    
    # Prepare for modeling
    X_train, X_test, y_train, y_test, features, scaler, imputer = prepare_model_data(df_encoded)
    
    # Save processed data
    if save:
        processed_data = {
            'df_processed': df_encoded,
            'X_train': X_train,
            'X_test': X_test,
            'y_train': y_train,
            'y_test': y_test,
            'features': features,
            'scaler': scaler,
            'imputer': imputer,
            'encoders': encoders
        }
        save_processed_data(processed_data, 'data/processed/processed_data.pkl')
    
    logger.info("="*60)
    logger.info("DATA PROCESSING COMPLETED")
    logger.info("="*60)
    
    # Return all components needed for modeling
    return df_encoded, X_train, X_test, y_train, y_test, features, scaler


if __name__ == "__main__":
    # Run processing pipeline
    df_processed, X_train, X_test, y_train, y_test, features, scaler = get_processed_data()
    print(f"\nProcessing complete!")
    print(f"Training set shape: {X_train.shape}")
    print(f"Test set shape: {X_test.shape}")
    print(f"Number of features: {len(features)}")
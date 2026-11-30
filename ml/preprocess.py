"""
Smart Session Guardian - Data Preprocessing Pipeline (ml/preprocess.py)

Responsibilities:
1. Load dataset from 'data/session_dataset.csv'.
2. Validate and handle missing values / imputations.
3. Prevent Data Leakage via Employee-Grouped Train/Test Splitting (80% train employees, 20% test employees).
4. Scale numerical features with StandardScaler fitted exclusively on training records.
5. Export scaler artifact to 'ml/saved_models/preprocessor.joblib'.
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

FEATURE_COLS = [
    "login_hour",
    "ip_address_change",
    "device_change",
    "new_device_status",
    "session_duration",
    "failed_login_attempts",
    "number_of_requests",
    "resource_access_frequency",
    "sensitive_resource_access",
    "behaviour_deviation"
]

TARGET_COL = "activity_label"
GROUP_COL = "employee_id"

def load_and_clean_data(dataset_path: str = None) -> pd.DataFrame:
    """
    Loads dataset and checks for/handles any missing values.
    """
    if dataset_path is None:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        dataset_path = os.path.join(base_dir, "data", "session_dataset.csv")

    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Session dataset not found at {dataset_path}. Run generate_data.py first.")

    df = pd.read_csv(dataset_path)

    # Impute missing values if any exist
    if df.isnull().sum().sum() > 0:
        for col in FEATURE_COLS:
            if df[col].isnull().sum() > 0:
                if df[col].dtype in [np.float64, np.float32]:
                    df[col] = df[col].fillna(df[col].median())
                else:
                    df[col] = df[col].fillna(df[col].mode()[0])

    return df

def split_data_anti_leakage(df: pd.DataFrame, train_ratio: float = 0.8, seed: int = 42):
    """
    Partitions the dataset strictly by Employee ID to prevent cross-session identity leakage.
    80% of employees are assigned to the training cohort, and 20% to the test cohort.
    """
    np.random.seed(seed)
    unique_employees = np.array(sorted(df[GROUP_COL].unique()))
    np.random.shuffle(unique_employees)

    n_train_emps = int(len(unique_employees) * train_ratio)
    train_emps = set(unique_employees[:n_train_emps])
    test_emps = set(unique_employees[n_train_emps:])

    train_df = df[df[GROUP_COL].isin(train_emps)].copy()
    test_df = df[df[GROUP_COL].isin(test_emps)].copy()

    return train_df, test_df, train_emps, test_emps

def prepare_preprocessor(dataset_path: str = None, save_artifact: bool = True):
    """
    Executes end-to-end preprocessing pipeline:
    - Loads data
    - Splits by employee group
    - Fits StandardScaler on train set only
    - Transforms both train and test sets
    - Persists preprocessor artifact
    """
    df = load_and_clean_data(dataset_path)
    train_df, test_df, train_emps, test_emps = split_data_anti_leakage(df, train_ratio=0.8, seed=42)

    X_train_raw = train_df[FEATURE_COLS].values
    y_train = train_df[TARGET_COL].values

    X_test_raw = test_df[FEATURE_COLS].values
    y_test = test_df[TARGET_COL].values

    # Fit scaler strictly on training data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_test_scaled = scaler.transform(X_test_raw)

    preprocessor_bundle = {
        "scaler": scaler,
        "feature_cols": FEATURE_COLS,
        "target_col": TARGET_COL,
        "group_col": GROUP_COL,
        "n_train_samples": len(train_df),
        "n_test_samples": len(test_df),
        "train_employees": list(train_emps),
        "test_employees": list(test_emps)
    }

    if save_artifact:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        models_dir = os.path.join(base_dir, "ml", "saved_models")
        os.makedirs(models_dir, exist_ok=True)
        artifact_path = os.path.join(models_dir, "preprocessor.joblib")
        joblib.dump(preprocessor_bundle, artifact_path)
        print(f"[+] Preprocessor artifact saved to: {artifact_path}")

    return {
        "X_train": X_train_scaled,
        "y_train": y_train,
        "X_test": X_test_scaled,
        "y_test": y_test,
        "train_df": train_df,
        "test_df": test_df,
        "scaler": scaler,
        "feature_cols": FEATURE_COLS
    }

if __name__ == "__main__":
    prep = prepare_preprocessor(save_artifact=True)
    print("\n[+] Preprocessing Complete:")
    print(f"    - Training samples: {len(prep['y_train'])} (Suspicious: {np.mean(prep['y_train']):.2%})")
    print(f"    - Testing samples : {len(prep['y_test'])} (Suspicious: {np.mean(prep['y_test']):.2%})")
    print(f"    - Features: {prep['feature_cols']}")

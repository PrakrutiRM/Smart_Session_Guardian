"""
Smart Session Guardian - Machine Learning Extension (train_model.py)

Trains an unsupervised Isolation Forest model for Zero-Trust session anomaly detection.
Enforces strict prevention of data leakage by performing user-grouped train/test split.
Exports trained model to 'experiments/isolation_forest.joblib'.
"""

import os
import joblib
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, roc_auc_score, precision_score, recall_score, f1_score
from experiments.generate_data import generate_session_dataset

FEATURE_COLS = [
    "hour_of_day",
    "device_is_known",
    "device_changed_mid_session",
    "ip_changed",
    "session_age_minutes",
    "failed_logins_recent",
    "request_rate",
    "resource_sensitivity"
]

def train_isolation_forest():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(base_dir, "session_telemetry_dataset.csv")

    if not os.path.exists(dataset_path):
        print("Dataset not found. Generating synthetic session dataset...")
        df = generate_session_dataset(1200)
        df.to_csv(dataset_path, index=False)
    else:
        df = pd.read_csv(dataset_path)

    print(f"Loaded dataset: {len(df)} records. Malicious ratio: {df['is_malicious'].mean():.2%}")

    # Prevent Data Leakage: Split by User ID (Users 1-30 Train, 31-40 Test)
    train_users = list(range(1, 31))
    test_users = list(range(31, 41))

    train_df = df[df["user_id"].isin(train_users)]
    test_df = df[df["user_id"].isin(test_users)]

    # For unsupervised anomaly detection, train primarily on baseline normal sessions
    # while allowing realistic background noise
    X_train = train_df[FEATURE_COLS]
    y_train = train_df["is_malicious"]

    X_test = test_df[FEATURE_COLS]
    y_test = test_df["is_malicious"]

    print(f"Train set: {len(X_train)} samples | Test set: {len(X_test)} samples")

    # Fit Isolation Forest
    # Note: contamination is expected proportion of anomalies (~15%)
    clf = IsolationForest(
        n_estimators=120,
        contamination=0.15,
        max_samples="auto",
        random_state=42
    )
    clf.fit(X_train)

    # In IsolationForest, -1 indicates anomaly, 1 indicates normal.
    # Convert to standard binary: 1 = anomaly, 0 = normal
    raw_preds = clf.predict(X_test)
    y_pred = np.where(raw_preds == -1, 1, 0)
    
    # Anomaly score (inverted decision function: higher = more anomalous)
    scores = -clf.decision_function(X_test)

    # Compute Metrics
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, scores)

    print("\n================ ML ISOLATION FOREST RESULTS ================")
    print(f"ROC-AUC Score : {auc:.4f}")
    print(f"Precision     : {prec:.4f}")
    print(f"Recall        : {rec:.4f}")
    print(f"F1-Score      : {f1:.4f}")
    print("=============================================================")
    print("\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Normal", "Malicious"]))

    # Save model
    model_path = os.path.join(base_dir, "isolation_forest.joblib")
    joblib.dump({
        "model": clf,
        "feature_cols": FEATURE_COLS,
        "metrics": {"auc": auc, "precision": prec, "recall": rec, "f1": f1}
    }, model_path)
    print(f"Model saved successfully to {model_path}")
    return clf, {"auc": auc, "precision": prec, "recall": rec, "f1": f1}

if __name__ == "__main__":
    train_isolation_forest()


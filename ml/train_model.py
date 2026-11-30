"""
Smart Session Guardian - Machine Learning Model Development (ml/train_model.py)

Trains two complementary Zero-Trust ML algorithms:
1. Isolation Forest (Unsupervised Anomaly Detection)
   - Trained on baseline normal employee session behaviors.
   - Detects unseen and zero-day behavioural outliers.
   - Generates anomaly predictions (0=Normal, 1=Anomaly) and calibrated anomaly scores (0.0 to 1.0).
   - Saved to 'ml/saved_models/isolation_forest.joblib'.

2. Random Forest Classifier (Supervised Classification)
   - Trained on multi-vector labelled session telemetry.
   - Predicts suspicious session probability P(Suspicious).
   - Evaluates and exports feature importance rankings.
   - Saved to 'ml/saved_models/random_forest.joblib'.
"""

import os
import sys

# Ensure project root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, precision_score, recall_score, f1_score
from ml.preprocess import prepare_preprocessor, FEATURE_COLS

def train_isolation_forest(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray, models_dir: str):
    """
    Trains an unsupervised Isolation Forest on normal baseline sessions (y_train == 0)
    with a small realistic contamination factor.
    """
    print("\n" + "="*60)
    print("[-] 1. Training Isolation Forest (Unsupervised Anomaly Detector)...")
    print("="*60)

    # Train primarily on normal baseline activity
    normal_mask = (y_train == 0)
    X_train_normal = X_train[normal_mask]

    iso_forest = IsolationForest(
        n_estimators=150,
        contamination=0.15,
        max_samples="auto",
        random_state=42,
        n_jobs=-1
    )
    iso_forest.fit(X_train_normal)

    # In scikit-learn IsolationForest: -1 is anomaly, 1 is inlier (normal)
    raw_preds = iso_forest.predict(X_test)
    y_pred_iso = np.where(raw_preds == -1, 1, 0)

    # Calibrate decision function: decision_function is negative for anomalies, positive for normal
    # Invert so higher values = higher anomaly score
    raw_scores = -iso_forest.decision_function(X_test)
    # Calibrated score mapped to [0.0, 1.0]
    min_score = np.min(raw_scores)
    max_score = np.max(raw_scores)
    calibrated_scores = (raw_scores - min_score) / (max_score - min_score + 1e-7)

    # Performance evaluation on held-out test cohort
    prec = precision_score(y_test, y_pred_iso, zero_division=0)
    rec = recall_score(y_test, y_pred_iso, zero_division=0)
    f1 = f1_score(y_test, y_pred_iso, zero_division=0)
    try:
        auc = roc_auc_score(y_test, calibrated_scores)
    except Exception:
        auc = 0.0

    print(f"[+] Isolation Forest Fitted:")
    print(f"    - Training Normal Samples: {len(X_train_normal)}")
    print(f"    - Test Samples Evaluated : {len(X_test)}")
    print(f"    - ROC-AUC                : {auc:.4f}")
    print(f"    - Precision              : {prec:.4f}")
    print(f"    - Recall (Detection Rate): {rec:.4f}")
    print(f"    - F1-Score               : {f1:.4f}")

    # Determine baseline score offset for production runtime
    train_raw_scores = -iso_forest.decision_function(X_train_normal)
    score_min_bound = float(np.percentile(train_raw_scores, 1))
    score_max_bound = float(np.percentile(train_raw_scores, 99)) + 0.35

    artifact = {
        "model": iso_forest,
        "feature_cols": FEATURE_COLS,
        "score_bounds": (score_min_bound, score_max_bound),
        "metrics": {"auc": float(auc), "precision": float(prec), "recall": float(rec), "f1": float(f1)}
    }

    out_path = os.path.join(models_dir, "isolation_forest.joblib")
    joblib.dump(artifact, out_path)
    print(f"[+] Isolation Forest model saved to: {out_path}")
    return iso_forest, artifact["metrics"]

def train_random_forest(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray, models_dir: str):
    """
    Trains a supervised Random Forest Classifier on multi-vector session telemetry,
    extracting feature importances and class probabilities.
    """
    print("\n" + "="*60)
    print("[-] 2. Training Random Forest Classifier (Supervised Zero-Trust)...")
    print("="*60)

    rf_clf = RandomForestClassifier(
        n_estimators=120,
        max_depth=12,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    rf_clf.fit(X_train, y_train)

    y_pred_rf = rf_clf.predict(X_test)
    y_prob_rf = rf_clf.predict_proba(X_test)[:, 1]

    # Metrics
    prec = precision_score(y_test, y_pred_rf, zero_division=0)
    rec = recall_score(y_test, y_pred_rf, zero_division=0)
    f1 = f1_score(y_test, y_pred_rf, zero_division=0)
    try:
        auc = roc_auc_score(y_test, y_prob_rf)
    except Exception:
        auc = 0.0

    print(f"[+] Random Forest Fitted:")
    print(f"    - Total Training Samples : {len(X_train)}")
    print(f"    - Test Samples Evaluated : {len(X_test)}")
    print(f"    - ROC-AUC                : {auc:.4f}")
    print(f"    - Precision              : {prec:.4f}")
    print(f"    - Recall (Detection Rate): {rec:.4f}")
    print(f"    - F1-Score               : {f1:.4f}")

    # Feature Importance
    importances = rf_clf.feature_importances_
    feat_imp = sorted(zip(FEATURE_COLS, importances), key=lambda x: x[1], reverse=True)
    print("\n    Feature Importance Rankings:")
    for rank, (feat, imp) in enumerate(feat_imp, 1):
        print(f"    {rank:2d}. {feat:<28} : {imp*100:6.2f}%")

    artifact = {
        "model": rf_clf,
        "feature_cols": FEATURE_COLS,
        "feature_importances": dict(feat_imp),
        "metrics": {"auc": float(auc), "precision": float(prec), "recall": float(rec), "f1": float(f1)}
    }

    out_path = os.path.join(models_dir, "random_forest.joblib")
    joblib.dump(artifact, out_path)
    print(f"[+] Random Forest model saved to: {out_path}")
    return rf_clf, artifact["metrics"]

def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models_dir = os.path.join(base_dir, "ml", "saved_models")
    os.makedirs(models_dir, exist_ok=True)

    # Preprocess data
    prep = prepare_preprocessor(save_artifact=True)

    # Train Isolation Forest
    train_isolation_forest(prep["X_train"], prep["y_train"], prep["X_test"], prep["y_test"], models_dir)

    # Train Random Forest
    train_random_forest(prep["X_train"], prep["y_train"], prep["X_test"], prep["y_test"], models_dir)

    print("\n" + "="*60)
    print("[+] All Machine Learning Models Successfully Trained and Saved!")
    print(f"    Directory: {models_dir}")
    print("="*60)

if __name__ == "__main__":
    main()

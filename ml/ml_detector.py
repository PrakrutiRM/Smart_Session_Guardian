"""
Smart Session Guardian - Real-Time ML Session Detector (ml/ml_detector.py)

Production inference service implementing Zero-Trust ML Session Telemetry Analysis:
- Loads pre-trained models (Isolation Forest, Random Forest, StandardScaler) at startup.
- ZERO RETRAINING on request handlers: provides ultra-low latency (< 5ms) inference.
- Combines unsupervised outlier detection with supervised classification.
- Delivers Explainable AI (XAI) feature attribution for security analysts.
"""

import os
import time
import joblib
import numpy as np
from typing import Dict, Any, List

class MLSessionDetector:
    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(MLSessionDetector, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self, models_dir: str = None):
        if self._initialized:
            return

        if models_dir is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            models_dir = os.path.join(base_dir, "ml", "saved_models")

        self.models_dir = models_dir
        self.preprocessor_path = os.path.join(models_dir, "preprocessor.joblib")
        self.iso_path = os.path.join(models_dir, "isolation_forest.joblib")
        self.rf_path = os.path.join(models_dir, "random_forest.joblib")

        self.scaler = None
        self.iso_model = None
        self.rf_model = None
        self.feature_cols = [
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
        self.iso_bounds = (-0.2, 0.4)
        self.feature_importances = {}
        self.is_ready = False

        self._load_artifacts()
        self._initialized = True

    def _load_artifacts(self):
        """Loads all serialized model bundles once during initialization."""
        try:
            if os.path.exists(self.preprocessor_path):
                prep_bundle = joblib.load(self.preprocessor_path)
                self.scaler = prep_bundle.get("scaler")
                if "feature_cols" in prep_bundle:
                    self.feature_cols = prep_bundle["feature_cols"]

            if os.path.exists(self.iso_path):
                iso_bundle = joblib.load(self.iso_path)
                self.iso_model = iso_bundle.get("model")
                self.iso_bounds = iso_bundle.get("score_bounds", (-0.2, 0.4))

            if os.path.exists(self.rf_path):
                rf_bundle = joblib.load(self.rf_path)
                self.rf_model = rf_bundle.get("model")
                self.feature_importances = rf_bundle.get("feature_importances", {})

            if self.scaler is not None and self.iso_model is not None and self.rf_model is not None:
                self.is_ready = True
                print("[+] [MLSessionDetector] All ML models loaded successfully into memory cache.")
            else:
                print("[-] [MLSessionDetector] Warning: One or more ML models not found. Running in heuristic fallback mode.")
        except Exception as e:
            print(f"[!] [MLSessionDetector] Error loading model artifacts: {e}")
            self.is_ready = False

    def predict_session(self, features: Dict[str, Any]) -> Dict[str, Any]:
        """
        Executes real-time inference on session telemetry.
        Returns anomaly flags, probabilities, combined ML risk score, and XAI explanations.
        """
        start_time = time.perf_counter()

        # Build feature vector matching training order
        raw_values = [
            float(features.get("login_hour", 12)),
            float(features.get("ip_address_change", 0)),
            float(features.get("device_change", 0)),
            float(features.get("new_device_status", 0)),
            float(features.get("session_duration", 15.0)),
            float(features.get("failed_login_attempts", 0)),
            float(features.get("number_of_requests", 20)),
            float(features.get("resource_access_frequency", 1.5)),
            float(features.get("sensitive_resource_access", 0)),
            float(features.get("behaviour_deviation", 0.05))
        ]

        # Heuristic fallback if models not loaded
        if not self.is_ready:
            latency_ms = (time.perf_counter() - start_time) * 1000
            heuristic_prob = min(1.0, (
                raw_values[2] * 0.40 + # device change
                raw_values[1] * 0.25 + # ip change
                raw_values[3] * 0.20 + # new device
                (raw_values[5] / 5.0) * 0.30 + # failed logins
                (raw_values[9]) * 0.35 # deviation
            ))
            return {
                "is_ready": False,
                "is_anomaly": heuristic_prob >= 0.5,
                "iso_forest_score": round(heuristic_prob, 4),
                "rf_suspicious_prob": round(heuristic_prob, 4),
                "rf_prediction": 1 if heuristic_prob >= 0.5 else 0,
                "ml_risk_score": int(round(heuristic_prob * 100)),
                "top_features": [],
                "explanation": "Heuristic fallback mode (models loading)",
                "latency_ms": round(latency_ms, 3)
            }

        # Vectorization and standardization
        X_raw = np.array([raw_values])
        X_scaled = self.scaler.transform(X_raw)

        # 1. Isolation Forest Inference
        raw_iso_pred = self.iso_model.predict(X_scaled)[0] # -1 anomaly, 1 inlier
        iso_is_anomaly = bool(raw_iso_pred == -1)

        raw_decision = float(-self.iso_model.decision_function(X_scaled)[0])
        # Normalize anomaly score to [0.0, 1.0]
        min_b, max_b = self.iso_bounds
        iso_score = float(np.clip((raw_decision - min_b) / (max_b - min_b + 1e-6), 0.0, 1.0))

        # 2. Random Forest Inference
        rf_pred = int(self.rf_model.predict(X_scaled)[0])
        rf_prob = float(self.rf_model.predict_proba(X_scaled)[0][1])
        rf_is_suspicious = bool(rf_pred == 1 or rf_prob >= 0.50)

        # Combined ML Risk Score (0 - 100)
        # Weights: 55% Supervised RF probability + 45% Unsupervised Isolation Forest score
        ml_risk_float = (0.55 * rf_prob + 0.45 * iso_score) * 100.0
        ml_risk_score = int(np.clip(round(ml_risk_float), 0, 100))

        # 3. Explainable AI Feature Attribution
        # Compare sample value with scaled feature magnitude and tree importance
        top_features = self._extract_top_contributing_features(raw_values, X_scaled[0])

        explanation_parts = []
        if rf_is_suspicious or iso_is_anomaly:
            if iso_is_anomaly:
                explanation_parts.append(f"Isolation Forest detected abnormal session profile (anomaly score: {iso_score:.2f})")
            if rf_prob >= 0.5:
                explanation_parts.append(f"Random Forest identified suspicious patterns (confidence: {rf_prob*100:.1f}%)")
            if top_features:
                primary = top_features[0]
                explanation_parts.append(f"Primary trigger: {primary['name']} ({primary['value']})")
            explanation = "; ".join(explanation_parts)
        else:
            explanation = "Session telemetry conforms to baseline enterprise employee profile."

        latency_ms = (time.perf_counter() - start_time) * 1000

        return {
            "is_ready": True,
            "is_anomaly": iso_is_anomaly,
            "iso_forest_score": round(iso_score, 4),
            "rf_suspicious_prob": round(rf_prob, 4),
            "rf_prediction": rf_pred,
            "is_suspicious": rf_is_suspicious,
            "ml_risk_score": ml_risk_score,
            "top_features": top_features,
            "explanation": explanation,
            "latency_ms": round(latency_ms, 3)
        }

    def _extract_top_contributing_features(self, raw_vals: List[float], scaled_vals: np.ndarray) -> List[Dict[str, Any]]:
        """Identifies which features contributed most to the anomalous verdict."""
        contributions = []
        for i, col in enumerate(self.feature_cols):
            imp = self.feature_importances.get(col, 0.1)
            # Deviation magnitude weighted by model feature importance
            magnitude = abs(scaled_vals[i]) * imp
            contributions.append({
                "feature": col,
                "name": col.replace("_", " ").title(),
                "value": raw_vals[i],
                "scaled_deviation": round(float(scaled_vals[i]), 3),
                "importance_weight": round(float(imp), 4),
                "contribution_score": round(float(magnitude), 4)
            })

        contributions.sort(key=lambda x: x["contribution_score"], reverse=True)
        return contributions[:3]

# Singleton instance for application-wide reuse
ml_detector = MLSessionDetector()

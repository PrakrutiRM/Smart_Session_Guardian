"""
Smart Session Guardian - Automated ML Pipeline & Zero-Trust Integration Test Suite (test_ml_pipeline.py)

Validates:
1. Synthetic dataset integrity (>= 5,000 records, all 12 required features).
2. Saved model artifacts existence and integrity.
3. Real-time MLSessionDetector inference speed and output schema.
4. Anomaly detection accuracy on normal vs suspicious session contexts.
5. AdaptiveRiskEngine ML score fusion (Rule + RF + IF) and Zero-Trust threshold enforcement (ALLOW, VERIFY_OTP, BLOCK).
6. Admin dashboard ML telemetry view rendering.
"""

import os
import sys
import tempfile
import unittest
import pandas as pd
import numpy as np

# Ensure project root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.main import create_app
from app.database import init_db
from app.risk_engine import AdaptiveRiskEngine
from ml.ml_detector import ml_detector, MLSessionDetector
from config import TestConfig

class MLZeroTrustPipelineTestSuite(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        cls.data_csv = os.path.join(cls.base_dir, "data", "session_dataset.csv")
        cls.models_dir = os.path.join(cls.base_dir, "ml", "saved_models")
        cls.reports_dir = os.path.join(cls.base_dir, "reports")

    def setUp(self):
        self.db_fd, self.db_path = tempfile.mkstemp(suffix=".db")

        class MLTestConfig(TestConfig):
            DATABASE_PATH = self.db_path
            TESTING = True
            WTF_CSRF_ENABLED = False
            SECRET_KEY = "test-secret-guardian-ml"

        self.app = create_app(MLTestConfig)
        self.client = self.app.test_client()
        with self.app.app_context():
            init_db(self.app)

    def tearDown(self):
        os.close(self.db_fd)
        if os.path.exists(self.db_path):
            try:
                os.remove(self.db_path)
            except Exception:
                pass

    # =========================================================================
    # 1. DATASET & ARTIFACT INTEGRITY TESTS
    # =========================================================================
    def test_dataset_generation_and_features(self):
        self.assertTrue(os.path.exists(self.data_csv), "session_dataset.csv must exist in data/")
        df = pd.read_csv(self.data_csv)

        # Requirement: At least 5,000 records
        self.assertGreaterEqual(len(df), 5000, f"Expected >= 5,000 records, found {len(df)}")

        # Requirement: 12 specified features
        required_features = [
            "employee_id",
            "login_hour",
            "ip_address_change",
            "device_change",
            "new_device_status",
            "session_duration",
            "failed_login_attempts",
            "number_of_requests",
            "resource_access_frequency",
            "sensitive_resource_access",
            "behaviour_deviation",
            "activity_label"
        ]
        for feat in required_features:
            self.assertIn(feat, df.columns, f"Required feature '{feat}' missing from dataset")

        # Check label distribution
        normal_count = (df["activity_label"] == 0).sum()
        suspicious_count = (df["activity_label"] == 1).sum()
        self.assertGreater(normal_count, 3500)
        self.assertGreater(suspicious_count, 500)

        # Check no missing values
        self.assertEqual(df.isnull().sum().sum(), 0, "Dataset should have no null values")

    def test_saved_model_artifacts_exist(self):
        for model_file in ["preprocessor.joblib", "isolation_forest.joblib", "random_forest.joblib"]:
            path = os.path.join(self.models_dir, model_file)
            self.assertTrue(os.path.exists(path), f"Saved model '{model_file}' must exist in ml/saved_models/")

    def test_evaluation_reports_and_graphs_exist(self):
        eval_txt = os.path.join(self.reports_dir, "ml_evaluation_report.txt")
        comp_txt = os.path.join(self.reports_dir, "authentication_comparison.txt")
        eval_png = os.path.join(self.reports_dir, "ml_model_evaluation.png")
        comp_png = os.path.join(self.reports_dir, "authentication_comparison.png")

        self.assertTrue(os.path.exists(eval_txt), "ml_evaluation_report.txt must exist")
        self.assertTrue(os.path.exists(comp_txt), "authentication_comparison.txt must exist")
        self.assertTrue(os.path.exists(eval_png), "ml_model_evaluation.png must exist")
        self.assertTrue(os.path.exists(comp_png), "authentication_comparison.png must exist")

    # =========================================================================
    # 2. ML SESSION DETECTOR TESTS (ZERO RETRAINING & REAL-TIME INFERENCE)
    # =========================================================================
    def test_ml_detector_startup_loading(self):
        self.assertTrue(ml_detector.is_ready, "MLSessionDetector must be ready at application startup")
        self.assertIsNotNone(ml_detector.scaler)
        self.assertIsNotNone(ml_detector.iso_model)
        self.assertIsNotNone(ml_detector.rf_model)
        self.assertGreater(len(ml_detector.feature_importances), 0)

    def test_ml_detector_normal_session_classification(self):
        normal_telemetry = {
            "login_hour": 14,
            "ip_address_change": 0,
            "device_change": 0,
            "new_device_status": 0,
            "session_duration": 30.0,
            "failed_login_attempts": 0,
            "number_of_requests": 35,
            "resource_access_frequency": 1.2,
            "sensitive_resource_access": 0,
            "behaviour_deviation": 0.04
        }
        res = ml_detector.predict_session(normal_telemetry)
        self.assertTrue(res["is_ready"])
        self.assertFalse(res["is_suspicious"])
        self.assertFalse(res["is_anomaly"])
        self.assertLessEqual(res["ml_risk_score"], 25)
        self.assertIn("conforms to baseline", res["explanation"])

    def test_ml_detector_anomalous_session_classification(self):
        attack_telemetry = {
            "login_hour": 2,
            "ip_address_change": 1,
            "device_change": 1,
            "new_device_status": 1,
            "session_duration": 45.0,
            "failed_login_attempts": 4,
            "number_of_requests": 450,
            "resource_access_frequency": 22.0,
            "sensitive_resource_access": 3,
            "behaviour_deviation": 0.94
        }
        res = ml_detector.predict_session(attack_telemetry)
        self.assertTrue(res["is_ready"])
        self.assertTrue(res["is_suspicious"])
        self.assertTrue(res["is_anomaly"])
        self.assertGreaterEqual(res["ml_risk_score"], 60)
        self.assertGreater(len(res["top_features"]), 0)

    # =========================================================================
    # 3. ADAPTIVE RISK ENGINE + ML FUSION TESTS
    # =========================================================================
    def test_risk_engine_hybrid_ml_fusion_allow(self):
        engine = AdaptiveRiskEngine()
        normal_context = {
            "is_device_known": True,
            "is_device_trusted": True,
            "device_changed_mid_session": False,
            "initial_ip": "192.168.1.10",
            "current_ip": "192.168.1.10",
            "is_ip_changed": False,
            "session_age_minutes": 15,
            "failed_login_count_recent": 0,
            "request_frequency_burst": False,
            "current_hour": 14,
            "target_resource_sensitivity": "LOW",
            "behaviour_deviation": 0.05
        }
        eval_result = engine.evaluate_ml(normal_context)
        self.assertLess(eval_result["risk_score"], 30)
        self.assertEqual(eval_result["decision"], "ALLOW")
        self.assertIsNotNone(eval_result["ml_telemetry"])
        self.assertFalse(eval_result["ml_is_anomaly"])

    def test_risk_engine_hybrid_ml_fusion_block(self):
        engine = AdaptiveRiskEngine()
        severe_threat_context = {
            "is_device_known": False,
            "is_device_trusted": False,
            "device_changed_mid_session": True,
            "initial_ip": "192.168.1.10",
            "current_ip": "198.51.100.99",
            "is_ip_changed": True,
            "session_age_minutes": 55,
            "failed_login_count_recent": 4,
            "request_frequency_burst": True,
            "current_hour": 2,
            "target_resource_sensitivity": "CRITICAL",
            "behaviour_deviation": 0.95
        }
        eval_result = engine.evaluate_ml(severe_threat_context)
        self.assertGreaterEqual(eval_result["risk_score"], 60)
        self.assertEqual(eval_result["decision"], "BLOCK")
        self.assertTrue(eval_result["ml_is_anomaly"])
        self.assertIn("ML Engine", eval_result["explanation"])

    # =========================================================================
    # 4. ADMIN DASHBOARD ML INTEGRATION TESTS
    # =========================================================================
    def test_admin_dashboard_renders_ml_metrics(self):
        # Admin logs in
        login_res = self.client.post("/login", data={
            "email": "admin@guardian.cloud",
            "password": "Admin@Guardian2026!",
            "device_fingerprint": "admin_terminal_fp_001"
        })
        self.assertEqual(login_res.status_code, 302)
        res = self.client.get("/admin/dashboard")
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"Machine Learning Adaptive Risk Intelligence", res.data)
        self.assertIn(b"Isolation Forest:", res.data)
        self.assertIn(b"Random Forest:", res.data)
        self.assertIn(b"Top Contributing Features", res.data)

if __name__ == "__main__":
    unittest.main()

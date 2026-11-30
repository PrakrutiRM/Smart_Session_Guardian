"""
Smart Session Guardian - Comprehensive Automated Test Suite (test_suite.py)
Uses standard library unittest with Flask test_client for zero-dependency test execution.
"""

import os
import sys
import tempfile
import unittest

# Ensure project root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.main import create_app
from app.database import init_db, get_db
from app.risk_engine import AdaptiveRiskEngine
from app.otp import OTPService
from app.session_monitor import SessionMonitor
from config import TestConfig

class ZeroTrustTestSuite(unittest.TestCase):

    def setUp(self):
        # Create temp file DB for test isolation
        self.db_fd, self.db_path = tempfile.mkstemp(suffix=".db")

        class RuntimeTestConfig(TestConfig):
            DATABASE_PATH = self.db_path
            TESTING = True
            WTF_CSRF_ENABLED = False
            SECRET_KEY = "test-secret-key-guardian-zero-trust"

        self.app = create_app(RuntimeTestConfig)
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
    # 1. RISK ENGINE TESTS
    # =========================================================================
    def test_risk_engine_baseline_allows(self):
        engine = AdaptiveRiskEngine()
        context = {
            "is_device_known": True,
            "is_device_trusted": True,
            "device_changed_mid_session": False,
            "initial_ip": "192.168.1.10",
            "current_ip": "192.168.1.10",
            "is_ip_changed": False,
            "session_age_minutes": 10,
            "failed_login_count_recent": 0,
            "request_frequency_burst": False,
            "current_hour": 14,
            "is_off_hours": False,
            "target_resource_sensitivity": "LOW"
        }
        res = engine.evaluate(context)
        self.assertEqual(res["risk_score"], 0)
        self.assertEqual(res["decision"], "ALLOW")
        self.assertEqual(len(res["signals"]), 0)

    def test_risk_engine_unknown_device_challenges(self):
        engine = AdaptiveRiskEngine()
        context = {
            "is_device_known": False,
            "is_device_trusted": False,
            "device_changed_mid_session": False,
            "initial_ip": "192.168.1.10",
            "current_ip": "192.168.1.10",
            "is_ip_changed": False,
            "session_age_minutes": 5,
            "failed_login_count_recent": 0,
            "target_resource_sensitivity": "LOW"
        }
        res = engine.evaluate(context)
        self.assertEqual(res["risk_score"], 30)
        self.assertEqual(res["decision"], "VERIFY_OTP")
        self.assertTrue(any(s["code"] == "UNKNOWN_DEVICE" for s in res["signals"]))

    def test_risk_engine_multi_signal_threat_blocks(self):
        engine = AdaptiveRiskEngine()
        context = {
            "is_device_known": False,
            "device_changed_mid_session": True, # +35
            "initial_ip": "192.168.1.10",
            "current_ip": "198.51.100.99",
            "is_ip_changed": True,              # +25
            "target_resource_sensitivity": "CRITICAL" # +25
        }
        res = engine.evaluate(context)
        self.assertEqual(res["risk_score"], 85)
        self.assertEqual(res["decision"], "BLOCK")

    # =========================================================================
    # 2. OTP ENGINE TESTS
    # =========================================================================
    def test_otp_generation_and_verification(self):
        with self.app.app_context():
            raw_otp, ch_id = OTPService.create_challenge(user_id=2, session_id="test-sess-otp", purpose="Unit Test")
            self.assertEqual(len(raw_otp), 6)
            self.assertTrue(raw_otp.isdigit())

            # Verify raw OTP is not stored in plaintext
            db = get_db()
            row = db.execute("SELECT * FROM otp_challenges WHERE id = ?", (ch_id,)).fetchone()
            self.assertNotEqual(row["otp_hash"], raw_otp)
            self.assertEqual(len(row["otp_hash"]), 64)

            # Incorrect attempt
            bad = OTPService.verify_otp(user_id=2, session_id="test-sess-otp", submitted_otp="000000")
            self.assertFalse(bad["success"])
            self.assertEqual(bad["attempts_remaining"], 2)

            # Correct attempt
            good = OTPService.verify_otp(user_id=2, session_id="test-sess-otp", submitted_otp=raw_otp)
            self.assertTrue(good["success"])
            self.assertEqual(good["reason"], "VERIFIED")

    def test_otp_exhaustion_lockout(self):
        with self.app.app_context():
            raw_otp, ch_id = OTPService.create_challenge(user_id=2, session_id="test-sess-lock", purpose="Lockout Test")
            OTPService.verify_otp(user_id=2, session_id="test-sess-lock", submitted_otp="111111")
            OTPService.verify_otp(user_id=2, session_id="test-sess-lock", submitted_otp="222222")
            final_res = OTPService.verify_otp(user_id=2, session_id="test-sess-lock", submitted_otp="333333")
            self.assertFalse(final_res["success"])
            self.assertEqual(final_res["reason"], "MAX_ATTEMPTS_EXCEEDED")

    # =========================================================================
    # 3. CONTINUOUS SESSION MONITOR TESTS
    # =========================================================================
    def test_session_creation_and_revocation(self):
        with self.app.app_context():
            sess_id = SessionMonitor.create_session(
                user_id=2,
                ip_address="192.168.1.100",
                device_fingerprint="alice_work_macbook_fp98234",
                user_agent="Test Browser Agent"
            )
            self.assertIsNotNone(sess_id)

            active = SessionMonitor.get_active_session(sess_id)
            self.assertIsNotNone(active)
            self.assertEqual(active["user_id"], 2)

            # Revoke
            SessionMonitor.revoke_session(session_id=sess_id, reason="Unit test revocation")
            revoked = SessionMonitor.get_active_session(sess_id)
            self.assertIsNone(revoked)

    def test_device_trust_detection(self):
        with self.app.app_context():
            # Alice pre-seeded device
            self.assertTrue(SessionMonitor.is_device_trusted(user_id=2, device_fingerprint="alice_work_macbook_fp98234"))
            # Unknown device
            self.assertFalse(SessionMonitor.is_device_trusted(user_id=2, device_fingerprint="alien_device_fp_999"))

    # =========================================================================
    # 4. AUTHENTICATION & ACCESS CONTROL TESTS
    # =========================================================================
    def test_employee_registration(self):
        res = self.client.post("/register", data={
            "email": "sarah.connor@guardian.cloud",
            "password": "Password2026!Secure",
            "full_name": "Sarah Connor",
            "department": "Cybersecurity Ops",
            "device_name": "Sarah Work Laptop"
        }, follow_redirects=True)
        self.assertEqual(res.status_code, 200)

        # Duplicate email test
        dup = self.client.post("/register", data={
            "email": "sarah.connor@guardian.cloud",
            "password": "Password2026!Secure",
            "full_name": "Sarah Duplicate",
            "department": "Cybersecurity Ops"
        }, follow_redirects=True)
        self.assertIn(b"already exists", dup.data)

    def test_login_and_logout(self):
        login_res = self.client.post("/login", data={
            "email": "alice.chen@guardian.cloud",
            "password": "Alice@Guardian2026!",
            "device_fingerprint": "alice_work_macbook_fp98234"
        }, follow_redirects=True)
        self.assertEqual(login_res.status_code, 200)
        self.assertIn(b"Alice Chen", login_res.data)

        logout_res = self.client.post("/logout", follow_redirects=True)
        self.assertEqual(logout_res.status_code, 200)
        self.assertIn(b"signed out", logout_res.data.lower())

    def test_admin_role_authorization(self):
        # Login as employee Bob
        self.client.post("/login", data={
            "email": "bob.miller@guardian.cloud",
            "password": "Bob@Guardian2026!",
            "device_fingerprint": "bob_thinkpad_fp77123"
        })
        # Attempt to access SOC admin dashboard
        res = self.client.get("/admin/dashboard")
        self.assertEqual(res.status_code, 403)

    def test_admin_dashboard_and_killswitch(self):
        # Alice logs in
        self.client.post("/login", data={
            "email": "alice.chen@guardian.cloud",
            "password": "Alice@Guardian2026!",
            "device_fingerprint": "alice_work_macbook_fp98234"
        })
        with self.client.session_transaction() as sess:
            alice_sess_id = sess["session_id"]

        # Admin logs in
        self.client.post("/login", data={
            "email": "admin@guardian.cloud",
            "password": "Admin@Guardian2026!",
            "device_fingerprint": "admin_terminal_fp_001"
        })
        soc_res = self.client.get("/admin/dashboard")
        self.assertEqual(soc_res.status_code, 200)
        self.assertIn(b"Enterprise Cybersecurity Command Center", soc_res.data)

        # Admin revokes Alice's session
        revoke_res = self.client.post(f"/admin/sessions/revoke/{alice_sess_id}", data={
            "reason": "Test Killswitch Execution"
        }, follow_redirects=True)
        self.assertEqual(revoke_res.status_code, 200)
        self.assertIn(b"revoked successfully", revoke_res.data)

    def test_zero_trust_document_access(self):
        # Alice logs in
        self.client.post("/login", data={
            "email": "alice.chen@guardian.cloud",
            "password": "Alice@Guardian2026!",
            "device_fingerprint": "alice_work_macbook_fp98234"
        })
        # LOW sensitivity document 4 requested from same trusted device
        res = self.client.get("/employee/document/4", headers={
            "X-Device-Fingerprint": "alice_work_macbook_fp98234"
        })
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"Zero-Trust Authorization Verified", res.data)

    def test_high_risk_request_blocked(self):
        # Alice logs in
        self.client.post("/login", data={
            "email": "alice.chen@guardian.cloud",
            "password": "Alice@Guardian2026!",
            "device_fingerprint": "alice_work_macbook_fp98234"
        })
        # Request CRITICAL doc with foreign IP (+25) and alien device (+30) and CRITICAL (+25) = Score 80 -> BLOCK
        res = self.client.get("/employee/document/2", headers={
            "X-Simulated-IP": "198.51.100.99",
            "X-Simulated-Device": "unregistered_kali_attacker_fp"
        })
        self.assertEqual(res.status_code, 403)
        self.assertIn(b"ZERO-TRUST POLICY VIOLATION INTERCEPTED", res.data)

    def test_benchmark_csv_download_endpoint(self):
        # Alice logs in
        self.client.post("/login", data={
            "email": "alice.chen@guardian.cloud",
            "password": "Alice@Guardian2026!",
            "device_fingerprint": "alice_work_macbook_fp98234"
        })
        csv_res = self.client.get("/experiments/download-csv")
        self.assertEqual(csv_res.status_code, 200)
        self.assertIn("text/csv", csv_res.mimetype)
        self.assertTrue(len(csv_res.data) > 0)
        csv_res.close()

if __name__ == "__main__":
    unittest.main()

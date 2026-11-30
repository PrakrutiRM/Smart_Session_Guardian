"""
Smart Session Guardian - Unit Tests for Adaptive OTP Engine (test_otp.py)
Uses standard library unittest with zero external test dependencies.
"""

import os
import sys
import tempfile
import unittest

# Ensure project root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.main import create_app
from app.database import init_db, get_db
from app.otp import OTPService
from config import TestConfig

class OTPServiceTestSuite(unittest.TestCase):

    def setUp(self):
        self.db_fd, self.db_path = tempfile.mkstemp(suffix=".db")

        class RuntimeTestConfig(TestConfig):
            DATABASE_PATH = self.db_path
            TESTING = True
            WTF_CSRF_ENABLED = False
            SECRET_KEY = "test-secret-key-guardian-otp"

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

    def test_otp_generation(self):
        print("\n[*] Testing OTP Generation...")
        otp = OTPService.generate_otp(6)
        self.assertEqual(len(otp), 6)
        self.assertTrue(otp.isdigit())
        print(f"    [+] Generated Secure 6-Digit OTP: {otp}")

    def test_otp_challenge_lifecycle(self):
        print("\n[*] Testing OTP Challenge Lifecycle...")
        with self.app.app_context():
            # User 2 (Alice Chen), Session test-sess-1
            raw_otp, ch_id = OTPService.create_challenge(user_id=2, session_id="test-sess-1", purpose="Unit Test")
            self.assertEqual(len(raw_otp), 6)
            self.assertGreater(ch_id, 0)
            print(f"    [+] Created Out-of-Band Challenge #{ch_id} (Code: {raw_otp})")

            # Check DB to confirm raw OTP is NOT stored in plaintext
            db = get_db()
            row = db.execute("SELECT * FROM otp_challenges WHERE id = ?", (ch_id,)).fetchone()
            self.assertNotEqual(row["otp_hash"], raw_otp)
            self.assertEqual(len(row["otp_hash"]), 64) # Salted SHA-256 hex string
            print(f"    [+] Verified Salted SHA-256 Storage: {row['otp_hash'][:24]}... (Zero Plaintext)")

            # Incorrect OTP attempt
            bad_res = OTPService.verify_otp(user_id=2, session_id="test-sess-1", submitted_otp="000000")
            self.assertFalse(bad_res["success"])
            self.assertEqual(bad_res["reason"], "INVALID_CODE")
            self.assertEqual(bad_res["attempts_remaining"], 2)
            print("    [+] Handled Invalid Code: Rejected, 2 attempts remaining")

            # Correct OTP attempt
            good_res = OTPService.verify_otp(user_id=2, session_id="test-sess-1", submitted_otp=raw_otp)
            self.assertTrue(good_res["success"])
            self.assertEqual(good_res["reason"], "VERIFIED")
            print("    [+] Handled Valid Code: Verification successful!")

            # Replay attempt: OTP already consumed
            replay_res = OTPService.verify_otp(user_id=2, session_id="test-sess-1", submitted_otp=raw_otp)
            self.assertFalse(replay_res["success"])
            self.assertEqual(replay_res["reason"], "NO_ACTIVE_CHALLENGE")
            print("    [+] Handled Replay Attack: Rejected consumed challenge")

    def test_otp_max_attempts_lockout(self):
        print("\n[*] Testing OTP 3-Attempt Lockout...")
        with self.app.app_context():
            raw_otp, ch_id = OTPService.create_challenge(user_id=2, session_id="test-sess-lockout", purpose="Lockout Test")
            
            # 3 invalid attempts
            OTPService.verify_otp(user_id=2, session_id="test-sess-lockout", submitted_otp="111111")
            OTPService.verify_otp(user_id=2, session_id="test-sess-lockout", submitted_otp="222222")
            final_attempt = OTPService.verify_otp(user_id=2, session_id="test-sess-lockout", submitted_otp="333333")

            self.assertFalse(final_attempt["success"])
            self.assertEqual(final_attempt["reason"], "MAX_ATTEMPTS_EXCEEDED")
            print("    [+] Lockout Enforced: 3 consecutive failed attempts triggered lockout")

if __name__ == "__main__":
    unittest.main()

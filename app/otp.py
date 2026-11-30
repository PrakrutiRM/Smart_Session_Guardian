"""
Smart Session Guardian - Adaptive OTP Engine (otp.py)

Implements time-limited, cryptographically secure, rate-limited One-Time Passwords (OTP).
Stores salted SHA-256 hashes instead of plaintext values.
Prevents brute-force attempts with strict retry budgets and automatic challenge invalidation.
"""

import secrets
import hashlib
import hmac
from datetime import datetime, timedelta
from typing import Tuple, Optional, Dict, Any
from app.database import get_db
from app.utils import utc_now, utc_now_str

class OTPService:
    EXPIRY_MINUTES = 5
    MAX_ATTEMPTS = 3

    @staticmethod
    def generate_otp(length: int = 6) -> str:
        """Generates a secure numeric OTP of specified length."""
        return "".join(secrets.choice("0123456789") for _ in range(length))

    @staticmethod
    def _hash_otp(otp_code: str, salt: str) -> str:
        """Hashes OTP using salted SHA-256."""
        combined = (salt + otp_code).encode("utf-8")
        return hashlib.sha256(combined).hexdigest()

    @classmethod
    def create_challenge(cls, user_id: int, session_id: str, purpose: str = "adaptive_verification") -> Tuple[str, int]:
        """
        Creates a time-limited OTP challenge.
        Returns (raw_otp_code, challenge_id).
        Note: The raw OTP is only returned to the caller to deliver (SMS/Email/Mock)
        and is NEVER persisted to the database.
        """
        db = get_db()
        raw_otp = cls.generate_otp(6)
        salt = secrets.token_hex(16)
        otp_hash = cls._hash_otp(raw_otp, salt)

        expires_at = utc_now() + timedelta(minutes=cls.EXPIRY_MINUTES)

        # Invalidate any existing unused challenges for this session
        db.execute("""
            UPDATE otp_challenges
            SET is_used = 1
            WHERE user_id = ? AND session_id = ? AND is_used = 0
        """, (user_id, session_id))

        cur = db.execute("""
            INSERT INTO otp_challenges (user_id, session_id, otp_hash, salt, expires_at, attempts_left, is_used, purpose)
            VALUES (?, ?, ?, ?, ?, ?, 0, ?)
        """, (user_id, session_id, otp_hash, salt, expires_at.strftime("%Y-%m-%d %H:%M:%S"), cls.MAX_ATTEMPTS, purpose))
        
        db.commit()
        return raw_otp, cur.lastrowid

    @classmethod
    def verify_otp(cls, user_id: int, session_id: str, submitted_otp: str) -> Dict[str, Any]:
        """
        Verifies a user-submitted OTP against the active challenge for the given session.
        Returns a dictionary with result status and diagnostic message.
        """
        db = get_db()
        now_str = utc_now_str()

        challenge = db.execute("""
            SELECT * FROM otp_challenges
            WHERE user_id = ? AND session_id = ? AND is_used = 0
            ORDER BY created_at DESC LIMIT 1
        """, (user_id, session_id)).fetchone()

        if not challenge:
            return {
                "success": False,
                "reason": "NO_ACTIVE_CHALLENGE",
                "message": "No active OTP challenge found for this session. A new challenge must be initiated."
            }

        # Check expiration
        expires_at_str = challenge["expires_at"]
        if isinstance(expires_at_str, str):
            expires_at = datetime.strptime(expires_at_str, "%Y-%m-%d %H:%M:%S")
        else:
            expires_at = expires_at_str

        if utc_now() > expires_at:
            db.execute("UPDATE otp_challenges SET is_used = 1 WHERE id = ?", (challenge["id"],))
            db.commit()
            return {
                "success": False,
                "reason": "EXPIRED",
                "message": "OTP challenge has expired. Please request a new verification code."
            }

        # Check remaining attempts
        attempts_left = challenge["attempts_left"]
        if attempts_left <= 0:
            db.execute("UPDATE otp_challenges SET is_used = 1 WHERE id = ?", (challenge["id"],))
            db.commit()
            return {
                "success": False,
                "reason": "MAX_ATTEMPTS_EXCEEDED",
                "message": "Maximum verification attempts exceeded. Session is subject to security quarantine."
            }

        # Verify hashed OTP using constant-time comparison
        expected_hash = challenge["otp_hash"]
        candidate_hash = cls._hash_otp(submitted_otp.strip(), challenge["salt"])

        if hmac.compare_digest(expected_hash, candidate_hash):
            # Success: Mark challenge used and update session
            db.execute("""
                UPDATE otp_challenges
                SET is_used = 1
                WHERE id = ?
            """, (challenge["id"],))

            db.execute("""
                UPDATE sessions
                SET otp_verified_at = ?
                WHERE id = ?
            """, (now_str, session_id))

            db.commit()
            return {
                "success": True,
                "reason": "VERIFIED",
                "message": "Zero-Trust OTP verification successful. Elevated access granted."
            }
        else:
            # Failed attempt
            new_attempts = attempts_left - 1
            if new_attempts <= 0:
                db.execute("UPDATE otp_challenges SET attempts_left = 0, is_used = 1 WHERE id = ?", (challenge["id"],))
            else:
                db.execute("UPDATE otp_challenges SET attempts_left = ? WHERE id = ?", (new_attempts, challenge["id"]))
            db.commit()

            if new_attempts <= 0:
                return {
                    "success": False,
                    "reason": "MAX_ATTEMPTS_EXCEEDED",
                    "attempts_remaining": 0,
                    "message": "Maximum verification attempts exceeded. Session is subject to security quarantine."
                }

            return {
                "success": False,
                "reason": "INVALID_CODE",
                "attempts_remaining": new_attempts,
                "message": f"Incorrect verification code. {new_attempts} attempt(s) remaining before lockdown."
            }

    @staticmethod
    def get_active_challenge_info(user_id: int, session_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves non-sensitive metadata about an active challenge for UI timers."""
        db = get_db()
        row = db.execute("""
            SELECT id, created_at, expires_at, attempts_left, purpose
            FROM otp_challenges
            WHERE user_id = ? AND session_id = ? AND is_used = 0
            ORDER BY created_at DESC LIMIT 1
        """, (user_id, session_id)).fetchone()

        if not row:
            return None
        return dict(row)

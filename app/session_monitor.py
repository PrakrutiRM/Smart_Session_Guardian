"""
Smart Session Guardian - Continuous Session Monitor (session_monitor.py)

Monitors every incoming request for authenticated sessions:
- Tracks session age and idle timeouts
- Detects mid-session IP network transitions
- Detects device fingerprint mutations
- Tracks request bursts (sliding window)
- Queries prior authentication failures
- Integrates with Adaptive Risk Engine to enforce Zero-Trust decisions
"""

import uuid
import time
import json
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Dict, Any, Optional, Tuple
from flask import request, current_app
from app.database import get_db
from app.risk_engine import risk_engine
from app.utils import utc_now, utc_now_str
from app.cloud_security import CloudSecurityAdapter

# In-memory sliding window cache for burst rate detection: session_id -> list of timestamps
_SESSION_REQUEST_TIMESTAMPS = defaultdict(list)

class SessionMonitor:

    @staticmethod
    def get_client_ip() -> str:
        """Extracts the true client IP address, handling proxy headers safely."""
        # Simulated test header support for demonstrations and security testing
        simulated_ip = request.headers.get("X-Simulated-IP")
        if simulated_ip:
            return simulated_ip.strip()

        if request.headers.getlist("X-Forwarded-For"):
            return request.headers.getlist("X-Forwarded-For")[0].split(",")[0].strip()
        return request.remote_addr or "127.0.0.1"

    @staticmethod
    def get_device_fingerprint() -> str:
        """
        Extracts device fingerprint from request headers or body.
        In modern web apps, the frontend computes a client hardware/canvas hash.
        Fallback to hashing User-Agent + Accept-Language if client hash not sent.
        """
        # Simulated test device header support for demonstrations
        simulated_fp = request.headers.get("X-Simulated-Device")
        if simulated_fp:
            return simulated_fp.strip()

        client_fp = request.headers.get("X-Device-Fingerprint")
        if client_fp:
            return client_fp.strip()

        ua = request.headers.get("User-Agent", "GenericBrowser")
        lang = request.headers.get("Accept-Language", "en-US")
        import hashlib
        return hashlib.sha256(f"{ua}|{lang}".encode()).hexdigest()[:24]

    @classmethod
    def create_session(cls, user_id: int, ip_address: str, device_fingerprint: str, user_agent: str) -> str:
        """Creates a new active zero-trust session in the database."""
        db = get_db()
        session_id = str(uuid.uuid4())
        now_str = utc_now_str()

        db.execute("""
            INSERT INTO sessions (
                id, user_id, initial_ip, current_ip,
                initial_device_fingerprint, current_device_fingerprint,
                user_agent, is_active, last_activity_at, created_at,
                current_risk_score
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?, 0)
        """, (
            session_id, user_id, ip_address, ip_address,
            device_fingerprint, device_fingerprint,
            user_agent, now_str, now_str
        ))
        db.commit()
        return session_id

    @classmethod
    def get_active_session(cls, session_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves active session details by session_id, or None if inactive/revoked."""
        if not session_id:
            return None
        db = get_db()
        row = db.execute("""
            SELECT s.*, u.email, u.full_name, u.role, u.department, u.is_active as user_is_active
            FROM sessions s
            JOIN users u ON s.user_id = u.id
            WHERE s.id = ? AND s.is_active = 1
        """, (session_id,)).fetchone()
        return dict(row) if row else None

    @classmethod
    def check_request_burst(cls, session_id: str) -> bool:
        """
        Sliding-window check: returns True if request frequency exceeds
        configured threshold within sliding window (e.g. >7 requests in 10s).
        """
        now = time.time()
        window = current_app.config.get("RAPID_REQUEST_WINDOW_SECONDS", 10)
        max_count = current_app.config.get("RAPID_REQUEST_MAX_COUNT", 7)

        timestamps = _SESSION_REQUEST_TIMESTAMPS[session_id]
        # Keep only timestamps in window
        _SESSION_REQUEST_TIMESTAMPS[session_id] = [t for t in timestamps if now - t <= window]
        _SESSION_REQUEST_TIMESTAMPS[session_id].append(now)

        return len(_SESSION_REQUEST_TIMESTAMPS[session_id]) > max_count

    @classmethod
    def get_failed_logins_count(cls, email: str, minutes: int = 15) -> int:
        """Counts recent unsuccessful login attempts for an email within the given window."""
        db = get_db()
        cutoff = (utc_now() - timedelta(minutes=minutes)).strftime("%Y-%m-%d %H:%M:%S")
        row = db.execute("""
            SELECT COUNT(*) as cnt FROM login_attempts
            WHERE email = ? AND success = 0 AND attempt_time >= ?
        """, (email, cutoff)).fetchone()
        return row["cnt"] if row else 0

    @classmethod
    def is_device_trusted(cls, user_id: int, device_fingerprint: str) -> bool:
        """Checks if device fingerprint exists in the employee's registered trusted devices table."""
        db = get_db()
        row = db.execute("""
            SELECT id, is_trusted FROM devices
            WHERE user_id = ? AND device_fingerprint = ?
        """, (user_id, device_fingerprint)).fetchone()
        return bool(row and row["is_trusted"] == 1)

    @classmethod
    def register_device(cls, user_id: int, fingerprint: str, name: str, dev_type: str = "Desktop", browser: str = "", os: str = ""):
        """Registers a device for an employee and marks it trusted."""
        db = get_db()
        now_str = utc_now_str()
        db.execute("""
            INSERT INTO devices (user_id, device_fingerprint, device_name, device_type, browser, os, is_trusted, first_seen_at, last_seen_at)
            VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?)
            ON CONFLICT(user_id, device_fingerprint) DO UPDATE SET
                device_name = excluded.device_name,
                is_trusted = 1,
                last_seen_at = excluded.last_seen_at
        """, (user_id, fingerprint, name, dev_type, browser, os, now_str, now_str))
        db.commit()

    @classmethod
    def revoke_device(cls, user_id: int, device_id: int) -> bool:
        """Untrusts or removes a registered device for an employee."""
        db = get_db()
        cur = db.execute("""
            UPDATE devices SET is_trusted = 0 WHERE id = ? AND user_id = ?
        """, (device_id, user_id))
        db.commit()
        return cur.rowcount > 0

    @classmethod
    def revoke_session(cls, session_id: str, admin_user_id: Optional[int] = None, reason: str = "Administrator Revocation"):
        """Terminates an active session and audits the action."""
        db = get_db()
        now_str = utc_now_str()
        db.execute("""
            UPDATE sessions
            SET is_active = 0, revoked_at = ?, revocation_reason = ?
            WHERE id = ?
        """, (now_str, reason, session_id))

        # Log audit event
        db.execute("""
            INSERT INTO security_events (
                user_id, session_id, event_type, risk_score, decision,
                signals, explanation, ip_address, device_fingerprint,
                target_resource, is_simulation
            ) VALUES (?, ?, 'SESSION_REVOKED', 100, 'BLOCK', ?, ?, '127.0.0.1', 'SYSTEM_ADMIN', 'SESSION_TERMINATION', 0)
        """, (
            admin_user_id, session_id,
            json.dumps([{"code": "ADMIN_REVOKE", "name": "Administrative Revocation", "weight": 100}]),
            f"Session {session_id[:8]} was manually terminated by security personnel. Reason: {reason}"
        ))
        db.commit()

    @classmethod
    def record_login_attempt(cls, email: str, ip_address: str, success: bool):
        """Records a login attempt for brute-force tracking."""
        db = get_db()
        db.execute("""
            INSERT INTO login_attempts (email, ip_address, success)
            VALUES (?, ?, ?)
        """, (email, ip_address, 1 if success else 0))
        db.commit()

    @classmethod
    def record_security_event(
        cls,
        user_id: Optional[int],
        session_id: Optional[str],
        event_type: str,
        risk_evaluation: Dict[str, Any],
        ip_address: str,
        device_fingerprint: str,
        target_resource: Optional[str] = None,
        is_simulation: bool = False
    ) -> int:
        """Persists security event telemetry for audit logging, SOC analytics, and risk explanations."""
        db = get_db()
        cur = db.execute("""
            INSERT INTO security_events (
                user_id, session_id, event_type, risk_score, decision,
                signals, explanation, ip_address, device_fingerprint,
                target_resource, is_simulation
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            user_id,
            session_id,
            event_type,
            risk_evaluation.get("risk_score", 0),
            risk_evaluation.get("decision", "ALLOW"),
            json.dumps(risk_evaluation.get("signals", [])),
            risk_evaluation.get("explanation", ""),
            ip_address,
            device_fingerprint,
            target_resource or "GENERAL_ACCESS",
            1 if is_simulation else 0
        ))
        db.commit()

        # If high risk incident or block, trigger real-time Cloud SOC dispatch
        if risk_evaluation.get("risk_score", 0) >= 60 or risk_evaluation.get("decision") == "BLOCK":
            CloudSecurityAdapter.dispatch_cloud_soc_alert({
                "event_type": event_type,
                "risk_score": risk_evaluation.get("risk_score", 0),
                "decision": risk_evaluation.get("decision", "BLOCK"),
                "explanation": risk_evaluation.get("explanation", ""),
                "target_resource": target_resource or "GENERAL_ACCESS",
                "ip_address": ip_address
            })

        return cur.lastrowid

    @classmethod
    def evaluate_request(
        cls,
        session_data: Dict[str, Any],
        target_resource_sensitivity: Optional[str] = None,
        simulated_context_override: Optional[Dict[str, Any]] = None
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Builds the complete continuous zero-trust context and evaluates it with the Adaptive Risk Engine.
        Returns: (risk_evaluation_result, telemetry_context)
        """
        user_id = session_data["user_id"]
        session_id = session_data["id"]
        current_ip = cls.get_client_ip()
        current_device_fp = cls.get_device_fingerprint()

        # Calculate session age
        created_at_val = session_data["created_at"]
        if isinstance(created_at_val, str):
            created_at = datetime.strptime(created_at_val, "%Y-%m-%d %H:%M:%S")
        else:
            created_at = created_at_val
        session_age_minutes = (utc_now() - created_at).total_seconds() / 60.0

        # Check device changes
        initial_device = session_data.get("initial_device_fingerprint", "")
        device_changed_mid_session = bool(initial_device and current_device_fp != initial_device)
        is_known = cls.is_device_trusted(user_id, current_device_fp)

        # Check IP changes
        initial_ip = session_data.get("initial_ip", "")
        ip_changed = bool(initial_ip and current_ip != initial_ip)

        # Behavioral & frequency checks
        is_burst = cls.check_request_burst(session_id)
        current_hour = utc_now().hour
        failed_count = cls.get_failed_logins_count(session_data.get("email", ""), minutes=15)

        # Cloud Datacenter & Proxy Threat Intelligence
        cloud_threat = CloudSecurityAdapter.inspect_cloud_ip_threat(current_ip)

        # Build context
        context = {
            "user_id": user_id,
            "session_id": session_id,
            "device_fingerprint": current_device_fp,
            "is_device_known": is_known,
            "is_device_trusted": is_known,
            "device_changed_mid_session": device_changed_mid_session,
            "initial_ip": initial_ip,
            "current_ip": current_ip,
            "is_ip_changed": ip_changed,
            "is_cloud_proxy": cloud_threat["is_cloud_proxy"],
            "asn_provider": cloud_threat["asn_provider"],
            "session_age_minutes": session_age_minutes,
            "failed_login_count_recent": failed_count,
            "request_frequency_burst": is_burst,
            "current_hour": current_hour,
            "target_resource_sensitivity": target_resource_sensitivity or "LOW",
        }

        # Apply simulation or manual overrides if supplied
        if simulated_context_override:
            context.update(simulated_context_override)

        # Evaluate risk score
        eval_result = risk_engine.evaluate(context)

        # Update session table with latest activity, IP, and score
        db = get_db()
        now_str = utc_now_str()
        db.execute("""
            UPDATE sessions
            SET current_ip = ?,
                current_device_fingerprint = ?,
                last_activity_at = ?,
                current_risk_score = ?
            WHERE id = ?
        """, (current_ip, current_device_fp, now_str, eval_result["risk_score"], session_id))
        db.commit()

        return eval_result, context

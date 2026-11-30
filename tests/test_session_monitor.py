"""
Unit Tests for Continuous Session Monitor (session_monitor.py)
"""

import time
import pytest
from app.session_monitor import SessionMonitor
from app.database import get_db

def test_session_lifecycle(app):
    with app.app_context():
        # Create session
        sess_id = SessionMonitor.create_session(
            user_id=2,
            ip_address="192.168.1.100",
            device_fingerprint="alice_work_macbook_fp98234",
            user_agent="Mozilla/5.0 Test"
        )
        assert sess_id is not None

        # Retrieve active session
        sess = SessionMonitor.get_active_session(sess_id)
        assert sess is not None
        assert sess["user_id"] == 2
        assert sess["initial_ip"] == "192.168.1.100"
        assert sess["is_active"] == 1

        # Revoke session
        SessionMonitor.revoke_session(session_id=sess_id, admin_user_id=1, reason="Test Revocation")
        revoked = SessionMonitor.get_active_session(sess_id)
        assert revoked is None

def test_device_trust_management(app):
    with app.app_context():
        # Alice has pre-seeded device
        is_trusted = SessionMonitor.is_device_trusted(user_id=2, device_fingerprint="alice_work_macbook_fp98234")
        assert is_trusted is True

        # Unknown device
        is_unknown = SessionMonitor.is_device_trusted(user_id=2, device_fingerprint="unknown_alien_fp_000")
        assert is_unknown is False

        # Register new device
        SessionMonitor.register_device(
            user_id=2,
            fingerprint="new_tablet_fp_12345",
            name="Alice iPad Pro",
            dev_type="Tablet"
        )
        assert SessionMonitor.is_device_trusted(user_id=2, device_fingerprint="new_tablet_fp_12345") is True

def test_failed_login_tracking(app):
    with app.app_context():
        email = "victim@guardian.cloud"
        SessionMonitor.record_login_attempt(email, "1.2.3.4", success=False)
        SessionMonitor.record_login_attempt(email, "1.2.3.4", success=False)
        SessionMonitor.record_login_attempt(email, "1.2.3.4", success=False)

        count = SessionMonitor.get_failed_logins_count(email, minutes=15)
        assert count == 3


"""
Integration Tests for Authentication, RBAC, and Zero-Trust Access Control (auth.py, admin.py, employee.py)
"""

import pytest
from app.database import get_db

def test_employee_registration(client):
    res = client.post("/register", data={
        "email": "new.hire@guardian.cloud",
        "password": "SuperSecurePassword2026!",
        "full_name": "New Hire Engineer",
        "department": "Engineering",
        "device_name": "New Dell XPS Workstation"
    }, follow_redirects=True)

    assert res.status_code == 200
    assert b"Registration successful" in res.data or b"enroll" in res.data.lower()

    # Verify duplicate email prevention
    dup_res = client.post("/register", data={
        "email": "new.hire@guardian.cloud",
        "password": "SuperSecurePassword2026!",
        "full_name": "Duplicate Person",
        "department": "Engineering"
    }, follow_redirects=True)
    assert b"already exists" in dup_res.data

def test_login_and_logout(client):
    # Valid login for Alice Chen
    login_res = client.post("/login", data={
        "email": "alice.chen@guardian.cloud",
        "password": "Alice@Guardian2026!",
        "device_fingerprint": "alice_work_macbook_fp98234"
    }, follow_redirects=True)

    assert login_res.status_code == 200
    assert b"Alice Chen" in login_res.data
    assert b"Continuous Surveillance Active" in login_res.data

    # Logout
    logout_res = client.post("/logout", follow_redirects=True)
    assert logout_res.status_code == 200
    assert b"signed out" in logout_res.data.lower()

def test_admin_rbac_protection(client):
    # Log in as normal employee (Bob Miller)
    client.post("/login", data={
        "email": "bob.miller@guardian.cloud",
        "password": "Bob@Guardian2026!",
        "device_fingerprint": "bob_thinkpad_fp77123"
    }, follow_redirects=True)

    # Bob attempts to access SOC Admin dashboard -> Expect 403 Forbidden
    admin_res = client.get("/admin/dashboard")
    assert admin_res.status_code == 403

def test_admin_can_access_dashboard_and_revoke_session(client):
    # 1. Log in as Alice to create an active employee session
    client.post("/login", data={
        "email": "alice.chen@guardian.cloud",
        "password": "Alice@Guardian2026!",
        "device_fingerprint": "alice_work_macbook_fp98234"
    })

    # Retrieve Alice's session id
    with client.session_transaction() as sess:
        alice_session_id = sess["session_id"]

    # 2. Log in as SOC Admin
    client.post("/login", data={
        "email": "admin@guardian.cloud",
        "password": "Admin@Guardian2026!",
        "device_fingerprint": "admin_terminal_fp_001"
    }, follow_redirects=True)

    # Admin accesses dashboard
    soc_res = client.get("/admin/dashboard")
    assert soc_res.status_code == 200
    assert b"Enterprise Cybersecurity Command Center" in soc_res.data

    # Admin revokes Alice's session
    revoke_res = client.post(f"/admin/sessions/revoke/{alice_session_id}", data={
        "reason": "Suspicious audit spike test"
    }, follow_redirects=True)
    assert revoke_res.status_code == 200
    assert b"revoked successfully" in revoke_res.data

def test_zero_trust_access_to_documents(client):
    # Log in as Alice with familiar device and familiar IP
    client.post("/login", data={
        "email": "alice.chen@guardian.cloud",
        "password": "Alice@Guardian2026!",
        "device_fingerprint": "alice_work_macbook_fp98234"
    }, follow_redirects=True)

    # Document 4 is LOW sensitivity: opens seamlessly
    res = client.get("/employee/document/4")
    assert res.status_code == 200
    assert b"Zero-Trust Authorization Verified" in res.data
    assert b"Guardian Cloud Security Architecture" in res.data

def test_high_risk_request_blocking(client):
    # Log in as Alice
    client.post("/login", data={
        "email": "alice.chen@guardian.cloud",
        "password": "Alice@Guardian2026!",
        "device_fingerprint": "alice_work_macbook_fp98234"
    })

    # Request Document 2 (CRITICAL sensitivity) with simulated hostile context:
    # Unknown device (+30) + IP mutated (+25) + CRITICAL sensitivity (+25) = Score 80 -> BLOCK!
    res = client.get("/employee/document/2", headers={
        "X-Simulated-IP": "203.0.113.199",
        "X-Simulated-Device": "hostile_attacker_kali_fp999"
    })

    # Zero-Trust Interceptor must block request with 403 Forbidden
    assert res.status_code == 403
    assert b"ZERO-TRUST POLICY VIOLATION INTERCEPTED" in res.data
    assert b"BLOCK" in res.data


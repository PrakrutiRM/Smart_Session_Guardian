"""
Smart Session Guardian - Security Simulation & Scenario Runner (simulation.py)

Provides an interactive sandbox to test, visualize, and demonstrate
all 8 Zero-Trust security scenarios specified in the master prompt.
Keeps simulated event telemetry separated via `is_simulation = 1`.
"""

import json
from flask import Blueprint, render_template, request, jsonify, g
from app.database import get_db
from app.auth import login_required
from app.risk_engine import risk_engine
from app.session_monitor import SessionMonitor
from app.otp import OTPService

simulation_bp = Blueprint("simulation", __name__, url_prefix="/simulation")

SCENARIOS = {
    "normal_login": {
        "id": "normal_login",
        "title": "Scenario 1: Normal Employee Login",
        "category": "Baseline",
        "description": "Alice Chen signs in from her enrolled MacBook Pro on the corporate internal network during regular working hours.",
        "params": {
            "device_known": True,
            "device_changed": False,
            "ip_changed": False,
            "initial_ip": "192.168.1.45",
            "current_ip": "192.168.1.45",
            "session_age_minutes": 10,
            "failed_logins": 0,
            "request_burst": False,
            "hour": 10,
            "sensitivity": "LOW"
        }
    },
    "new_device": {
        "id": "new_device",
        "title": "Scenario 2: Login from a New / Unregistered Device",
        "category": "Device Anomaly",
        "description": "Alice Chen attempts login from an unregistered personal tablet with an unfamiliar hardware fingerprint.",
        "params": {
            "device_known": False,
            "device_changed": False,
            "ip_changed": False,
            "initial_ip": "192.168.1.45",
            "current_ip": "192.168.1.45",
            "session_age_minutes": 5,
            "failed_logins": 0,
            "request_burst": False,
            "hour": 11,
            "sensitivity": "LOW"
        }
    },
    "ip_change": {
        "id": "ip_change",
        "title": "Scenario 3: Mid-Session IP Address Change",
        "category": "Network Anomaly",
        "description": "An ongoing active session transitions from the corporate office WiFi to an unexpected public VPN or mobile carrier subnet.",
        "params": {
            "device_known": True,
            "device_changed": False,
            "ip_changed": True,
            "initial_ip": "192.168.1.45",
            "current_ip": "198.51.100.77",
            "session_age_minutes": 25,
            "failed_logins": 0,
            "request_burst": False,
            "hour": 14,
            "sensitivity": "MEDIUM"
        }
    },
    "failed_logins": {
        "id": "failed_logins",
        "title": "Scenario 4: Multiple Prior Failed Login Attempts",
        "category": "Credential Threat",
        "description": "An authentication attempt follows four rapid failed password submissions, indicating possible password spraying or guessing.",
        "params": {
            "device_known": True,
            "device_changed": False,
            "ip_changed": False,
            "initial_ip": "192.168.1.45",
            "current_ip": "192.168.1.45",
            "session_age_minutes": 2,
            "failed_logins": 4,
            "request_burst": False,
            "hour": 15,
            "sensitivity": "LOW"
        }
    },
    "unusual_time": {
        "id": "unusual_time",
        "title": "Scenario 5: Anomalous Off-Hours Access",
        "category": "Temporal Anomaly",
        "description": "Employee credentials access company data at 03:20 AM UTC, outside normal business operating profile.",
        "params": {
            "device_known": True,
            "device_changed": False,
            "ip_changed": False,
            "initial_ip": "192.168.1.45",
            "current_ip": "192.168.1.45",
            "session_age_minutes": 15,
            "failed_logins": 0,
            "request_burst": False,
            "hour": 3,
            "sensitivity": "MEDIUM"
        }
    },
    "suspicious_download": {
        "id": "suspicious_download",
        "title": "Scenario 6: Suspicious Cloud Document Exfiltration",
        "category": "Asset Exfiltration",
        "description": "High request burst velocity targeting the Production Kubernetes Vault API keys document (CRITICAL sensitivity).",
        "params": {
            "device_known": True,
            "device_changed": False,
            "ip_changed": False,
            "initial_ip": "192.168.1.45",
            "current_ip": "192.168.1.45",
            "session_age_minutes": 35,
            "failed_logins": 0,
            "request_burst": True,
            "hour": 16,
            "sensitivity": "CRITICAL"
        }
    },
    "multiple_signals": {
        "id": "multiple_signals",
        "title": "Scenario 7: Multi-Vector Threat (Compromised Session)",
        "category": "High Threat Attack",
        "description": "Severe threat combination: Stolen session cookie used from an unfamiliar device, changed foreign IP, off-hours, and requesting root credentials.",
        "params": {
            "device_known": False,
            "device_changed": True,
            "ip_changed": True,
            "initial_ip": "192.168.1.45",
            "current_ip": "203.0.113.88",
            "session_age_minutes": 75,
            "failed_logins": 3,
            "request_burst": True,
            "hour": 2,
            "sensitivity": "CRITICAL"
        }
    },
    "failed_otp": {
        "id": "failed_otp",
        "title": "Scenario 8: Exhausted OTP Verification Failures",
        "category": "MFA Defeat",
        "description": "Attacker intercepts or initiates session challenge but repeatedly enters wrong verification codes, exceeding 3 maximum allowed attempts.",
        "params": {
            "device_known": False,
            "device_changed": False,
            "ip_changed": True,
            "initial_ip": "192.168.1.45",
            "current_ip": "198.51.100.99",
            "session_age_minutes": 15,
            "failed_logins": 0,
            "request_burst": False,
            "hour": 14,
            "sensitivity": "HIGH",
            "otp_exhausted": True
        }
    }
}

@simulation_bp.route("/")
@login_required
def index():
    """Renders the interactive simulation workbench."""
    return render_template("simulation.html", scenarios=SCENARIOS)

@simulation_bp.route("/api/run", methods=["POST"])
@login_required
def run_simulation():
    """
    Executes a simulation scenario or custom payload.
    Calculates explainable risk score and records simulated telemetry.
    """
    data = request.get_json() or {}
    scenario_id = data.get("scenario_id")

    if scenario_id and scenario_id in SCENARIOS:
        params = SCENARIOS[scenario_id]["params"].copy()
    else:
        params = data.get("custom_params", {})

    # Construct context for risk engine
    device_known = bool(params.get("device_known", True))
    device_changed = bool(params.get("device_changed", False))
    ip_changed = bool(params.get("ip_changed", False))
    initial_ip = params.get("initial_ip", "192.168.1.45")
    current_ip = params.get("current_ip", "192.168.1.45")
    session_age = float(params.get("session_age_minutes", 10))
    failed_logins = int(params.get("failed_logins", 0))
    request_burst = bool(params.get("request_burst", False))
    hour = int(params.get("hour", 14))
    sensitivity = params.get("sensitivity", "LOW")
    otp_exhausted = bool(params.get("otp_exhausted", False))

    context = {
        "user_id": g.user.get("user_id", 1),
        "session_id": "sim-session-" + scenario_id if scenario_id else "sim-custom",
        "device_fingerprint": "sim-fingerprint-9941",
        "is_device_known": device_known,
        "is_device_trusted": device_known,
        "device_changed_mid_session": device_changed,
        "initial_ip": initial_ip,
        "current_ip": current_ip,
        "is_ip_changed": ip_changed,
        "session_age_minutes": session_age,
        "failed_login_count_recent": failed_logins,
        "request_frequency_burst": request_burst,
        "current_hour": hour,
        "is_off_hours": (hour < 5 or hour >= 23),
        "target_resource_sensitivity": sensitivity
    }

    # Evaluate using Adaptive Risk Engine
    eval_result = risk_engine.evaluate(context)

    # Special handling for Scenario 8 (OTP Exhaustion)
    if otp_exhausted:
        eval_result["risk_score"] = max(eval_result["risk_score"], 85)
        eval_result["decision"] = "BLOCK"
        eval_result["signals"].append({
            "code": "OTP_LIMIT_EXCEEDED",
            "name": "Adaptive OTP Max Attempts Exceeded",
            "weight": 50,
            "detail": "3 invalid verification codes were entered consecutively. Session revoked.",
            "category": "CHALLENGE"
        })
        eval_result["explanation"] = (
            "Critical Security Violation (Score: 85/100): Maximum allowable step-up OTP attempts (3) have been exhausted. "
            "Attacker was unable to satisfy secondary cryptographic challenge. Session terminated and quarantined."
        )
        eval_result["recommended_action"] = "Terminate session immediately and notify SOC team of compromised credentials."

    # Record simulated event for audit observation (tagged is_simulation = 1)
    db = get_db()
    db.execute("""
        INSERT INTO security_events (
            user_id, session_id, event_type, risk_score, decision,
            signals, explanation, ip_address, device_fingerprint,
            target_resource, is_simulation
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
    """, (
        g.user.get("user_id", 1),
        context["session_id"],
        f"SIMULATION_{scenario_id.upper() if scenario_id else 'CUSTOM'}",
        eval_result["risk_score"],
        eval_result["decision"],
        json.dumps(eval_result["signals"]),
        eval_result["explanation"],
        current_ip,
        context["device_fingerprint"],
        f"SIM_DOC_{sensitivity}"
    ))
    db.commit()

    return jsonify({
        "success": True,
        "scenario_id": scenario_id,
        "evaluation": eval_result,
        "context": context
    })

@simulation_bp.route("/api/clear-history", methods=["POST"])
@login_required
def clear_simulation_history():
    """Clears all simulated events without touching production telemetry."""
    db = get_db()
    db.execute("DELETE FROM security_events WHERE is_simulation = 1")
    db.commit()
    return jsonify({"success": True, "message": "Simulation telemetry cleared successfully."})


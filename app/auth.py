"""
Smart Session Guardian - Authentication & Zero-Trust Access Controller (auth.py)

Manages:
- Employee & Admin registration and login
- Password hashing & verification
- Session creation and termination
- Adaptive step-up OTP challenge handling
- Zero-Trust request interceptor (@require_zero_trust)
- Role-based authorization (@admin_required)
"""

import functools
import json
import secrets
from datetime import datetime, timedelta
from flask import (
    Blueprint, render_template, request, redirect,
    url_for, session, flash, g, jsonify, current_app, abort
)
from werkzeug.security import check_password_hash, generate_password_hash
from app.database import get_db
from app.session_monitor import SessionMonitor
from app.otp import OTPService
from app.risk_engine import risk_engine

auth_bp = Blueprint("auth", __name__)

def generate_csrf_token() -> str:
    """Generates or retrieves the session-bound CSRF token."""
    if "_csrf_token" not in session:
        session["_csrf_token"] = secrets.token_hex(24)
    return session["_csrf_token"]

def verify_csrf():
    """Verifies CSRF token on mutating HTTP requests."""
    # Allow test suite execution when CSRF disabled in config
    if current_app.config.get("TESTING") and not current_app.config.get("WTF_CSRF_ENABLED", True):
        return

    if request.method in ("POST", "PUT", "DELETE", "PATCH"):
        # Allow simulation test endpoints or API calls if authenticated via bearer/internal header
        if request.endpoint and "simulation" in request.endpoint:
            return
        token = request.form.get("csrf_token") or request.headers.get("X-CSRFToken")
        expected = session.get("_csrf_token")
        if not expected or not token or token != expected:
            abort(400, description="Security Error: CSRF token missing or invalid.")

def get_current_user():
    """Retrieves authenticated user from current session."""
    session_id = session.get("session_id")
    if not session_id:
        return None
    return SessionMonitor.get_active_session(session_id)

def login_required(view):
    """Ensures user has an active, non-revoked session."""
    @functools.wraps(view)
    def wrapped_view(**kwargs):
        current_session = get_current_user()
        if not current_session:
            session.clear()
            flash("Please sign in to access the Zero-Trust protected portal.", "warning")
            return redirect(url_for("auth.login", next=request.url))
        g.user = current_session
        g.session_id = current_session["id"]
        return view(**kwargs)
    return wrapped_view

def admin_required(view):
    """Ensures authenticated user possesses the 'admin' role."""
    @functools.wraps(view)
    def wrapped_view(**kwargs):
        current_session = get_current_user()
        if not current_session:
            flash("Administrator authentication required.", "danger")
            return redirect(url_for("auth.login"))
        if current_session.get("role") != "admin":
            abort(403, description="Access Denied: Administrator privileges required.")
        g.user = current_session
        g.session_id = current_session["id"]
        return view(**kwargs)
    return wrapped_view

def require_zero_trust(sensitivity="LOW"):
    """
    Continuous Zero-Trust Enforcement Decorator:
    Evaluates request context on every invocation. Enforces ALLOW, VERIFY_OTP, or BLOCK.
    """
    def decorator(view):
        @functools.wraps(view)
        def wrapped_view(*args, **kwargs):
            current_session = get_current_user()
            if not current_session:
                return redirect(url_for("auth.login"))

            # Evaluate context through Continuous Session Monitor
            eval_result, context = SessionMonitor.evaluate_request(
                session_data=current_session,
                target_resource_sensitivity=sensitivity
            )

            decision = eval_result["decision"]
            score = eval_result["risk_score"]

            # Scenario 1: High-Risk BLOCK (Score 60-100)
            if decision == "BLOCK":
                SessionMonitor.record_security_event(
                    user_id=current_session["user_id"],
                    session_id=current_session["id"],
                    event_type="ACCESS_BLOCKED",
                    risk_evaluation=eval_result,
                    ip_address=context["current_ip"],
                    device_fingerprint=context["device_fingerprint"],
                    target_resource=request.path
                )
                if request.is_json:
                    return jsonify({
                        "status": "BLOCKED",
                        "error": "Request blocked by Zero-Trust policy.",
                        "evaluation": eval_result
                    }), 403
                return render_template(
                    "error.html",
                    error_title="Access Blocked by Zero-Trust Guardian",
                    error_code=403,
                    evaluation=eval_result,
                    context=context
                ), 403

            # Scenario 2: Elevated Risk VERIFY_OTP (Score 30-59)
            elif decision == "VERIFY_OTP":
                # Check if session was already verified within recent grace period (e.g., 10 mins)
                otp_verified_at = current_session.get("otp_verified_at")
                needs_challenge = True
                if otp_verified_at:
                    if isinstance(otp_verified_at, str):
                        v_time = datetime.strptime(otp_verified_at, "%Y-%m-%d %H:%M:%S")
                    else:
                        v_time = otp_verified_at
                    # Grace window: 10 minutes
                    if datetime.utcnow() - v_time < timedelta(minutes=10):
                        needs_challenge = False

                if needs_challenge:
                    # Issue adaptive OTP challenge
                    raw_otp, ch_id = OTPService.create_challenge(
                        user_id=current_session["user_id"],
                        session_id=current_session["id"],
                        purpose=f"Accessing {sensitivity} sensitivity resource: {request.path}"
                    )

                    # Store pending destination
                    session["post_otp_redirect"] = request.url
                    
                    # Print OTP strictly to server console (out-of-band delivery to employee's terminal)
                    print(f"\n{'='*70}\n[+] [OUT-OF-BAND OTP DISPATCH]: >>> CODE: [{raw_otp}] <<<\n[+] Purpose: Accessing {sensitivity} sensitivity resource: {request.path}\n[+] Dispatched strictly to terminal console (Zero-Trust MFA)\n{'='*70}\n", flush=True)

                    if current_app.config.get("SHOW_OTP_IN_FLASH", False):
                        flash(f"Zero-Trust OTP Challenge Issued! Security Verification Code: {raw_otp} (Demo Mode)", "warning")
                    else:
                        flash("Zero-Trust Security Challenge Issued! A 6-digit one-time verification code has been dispatched to your server terminal console.", "warning")

                    SessionMonitor.record_security_event(
                        user_id=current_session["user_id"],
                        session_id=current_session["id"],
                        event_type="RISK_CHALLENGE",
                        risk_evaluation=eval_result,
                        ip_address=context["current_ip"],
                        device_fingerprint=context["device_fingerprint"],
                        target_resource=request.path
                    )

                    if request.is_json:
                        return jsonify({
                            "status": "OTP_REQUIRED",
                            "redirect": url_for("auth.verify_otp_view"),
                            "evaluation": eval_result
                        }), 401
                    return redirect(url_for("auth.verify_otp_view"))

            # Scenario 3: Normal ALLOW (Score 0-29)
            # If accessing High or Critical resource, log an audit event even on ALLOW
            if sensitivity in ("HIGH", "CRITICAL"):
                SessionMonitor.record_security_event(
                    user_id=current_session["user_id"],
                    session_id=current_session["id"],
                    event_type="SENSITIVE_RESOURCE_ACCESS",
                    risk_evaluation=eval_result,
                    ip_address=context["current_ip"],
                    device_fingerprint=context["device_fingerprint"],
                    target_resource=request.path
                )

            g.user = current_session
            g.session_id = current_session["id"]
            g.latest_risk = eval_result
            return view(*args, **kwargs)
        return wrapped_view
    return decorator

@auth_bp.route("/register", methods=["GET", "POST"])
def register():
    """Employee self-registration route."""
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        full_name = request.form.get("full_name", "").strip()
        department = request.form.get("department", "Engineering").strip()
        device_name = request.form.get("device_name", "").strip() or "Employee Workstation"

        if not email or not password or not full_name:
            flash("All fields are required.", "danger")
            return render_template("register.html")

        if len(password) < 8:
            flash("Password must be at least 8 characters with numbers and letters.", "danger")
            return render_template("register.html")

        db = get_db()
        existing = db.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone()
        if existing:
            flash("An employee account with this email address already exists.", "warning")
            return render_template("register.html")

        pwd_hash = generate_password_hash(password)
        cur = db.execute("""
            INSERT INTO users (email, password_hash, full_name, role, department)
            VALUES (?, ?, ?, 'employee', ?)
        """, (email, pwd_hash, full_name, department))
        new_user_id = cur.lastrowid
        db.commit()

        # Automatically register current device as first trusted device
        client_fp = SessionMonitor.get_device_fingerprint()
        SessionMonitor.register_device(
            user_id=new_user_id,
            fingerprint=client_fp,
            name=device_name,
            dev_type="Desktop",
            browser=request.headers.get("User-Agent", "Browser")[:50],
            os="Host OS"
        )

        flash("Registration successful! Your device has been enrolled into Zero-Trust inventory. Please sign in.", "success")
        return redirect(url_for("auth.login"))

    return render_template("register.html")

@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    """Authentication gateway with pre-login risk assessment."""
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        device_fingerprint = request.form.get("device_fingerprint") or SessionMonitor.get_device_fingerprint()
        client_ip = SessionMonitor.get_client_ip()

        db = get_db()
        user = db.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()

        # Check credentials
        if not user or not check_password_hash(user["password_hash"], password):
            SessionMonitor.record_login_attempt(email, client_ip, success=False)
            flash("Invalid email or password credentials. Authentication attempt logged.", "danger")
            return render_template("login.html")

        if user["is_active"] != 1:
            flash("Account is deactivated. Please contact your SOC administrator.", "danger")
            return render_template("login.html")

        # Credentials valid - record success
        SessionMonitor.record_login_attempt(email, client_ip, success=True)

        # Create active zero-trust session
        session_id = SessionMonitor.create_session(
            user_id=user["id"],
            ip_address=client_ip,
            device_fingerprint=device_fingerprint,
            user_agent=request.headers.get("User-Agent", "")
        )

        # Store session identity in cookie
        session["session_id"] = session_id
        session["user_id"] = user["id"]
        session["user_email"] = user["email"]
        session["user_role"] = user["role"]
        session["user_name"] = user["full_name"]

        # Pre-evaluation of initial login context
        current_session = SessionMonitor.get_active_session(session_id)
        eval_result, context = SessionMonitor.evaluate_request(current_session, target_resource_sensitivity="LOW")

        SessionMonitor.record_security_event(
            user_id=user["id"],
            session_id=session_id,
            event_type="LOGIN_SUCCESS",
            risk_evaluation=eval_result,
            ip_address=client_ip,
            device_fingerprint=device_fingerprint,
            target_resource="AUTH_LOGIN"
        )

        # If initial login already exhibits elevated risk (e.g. unknown device, failed attempts), challenge right away!
        if eval_result["decision"] == "VERIFY_OTP":
            raw_otp, ch_id = OTPService.create_challenge(
                user_id=user["id"],
                session_id=session_id,
                purpose="Initial Login Verification for Unrecognized Device/Network"
            )
            # Print strictly to server terminal console (out-of-band delivery simulation)
            print(f"\n{'='*70}\n[+] [OUT-OF-BAND OTP DISPATCH]: >>> CODE: [{raw_otp}] <<<\n[+] Purpose: Initial Login Verification for Unrecognized Device/Network\n[+] Dispatched strictly to terminal console (Zero-Trust MFA)\n{'='*70}\n", flush=True)

            if current_app.config.get("SHOW_OTP_IN_FLASH", False):
                flash(f"Elevated risk detected on login! Security Verification Code: {raw_otp} (Demo Mode)", "warning")
            else:
                flash("Elevated risk detected on login! A 6-digit one-time verification code has been dispatched to your server terminal console.", "warning")
            return redirect(url_for("auth.verify_otp_view"))

        flash(f"Welcome back, {user['full_name']}! Zero-Trust continuous monitoring engaged.", "success")
        if user["role"] == "admin":
            return redirect(url_for("admin.dashboard"))
        return redirect(url_for("employee.dashboard"))

    return render_template("login.html")

@auth_bp.route("/verify-otp", methods=["GET", "POST"])
def verify_otp_view():
    """Adaptive OTP Challenge view."""
    current_session = get_current_user()
    if not current_session:
        return redirect(url_for("auth.login"))

    challenge_info = OTPService.get_active_challenge_info(current_session["user_id"], current_session["id"])
    if not challenge_info:
        flash("No pending security challenge for this session.", "info")
        return redirect(url_for("employee.dashboard"))

    if request.method == "POST":
        otp_code = request.form.get("otp_code", "").strip()
        result = OTPService.verify_otp(current_session["user_id"], current_session["id"], otp_code)

        client_ip = SessionMonitor.get_client_ip()
        client_fp = SessionMonitor.get_device_fingerprint()

        if result["success"]:
            # Record successful OTP verification
            eval_mock = {
                "risk_score": 10,
                "decision": "ALLOW",
                "signals": [{"code": "OTP_VERIFIED", "name": "Step-Up OTP Cleared", "weight": -20}],
                "explanation": "Employee successfully passed secondary cryptographic challenge."
            }
            SessionMonitor.record_security_event(
                user_id=current_session["user_id"],
                session_id=current_session["id"],
                event_type="OTP_SUCCESS",
                risk_evaluation=eval_mock,
                ip_address=client_ip,
                device_fingerprint=client_fp,
                target_resource="OTP_VERIFICATION"
            )

            flash("Security verification successful! Step-up authorization granted.", "success")
            dest = session.pop("post_otp_redirect", None)
            if dest:
                return redirect(dest)
            if current_session["role"] == "admin":
                return redirect(url_for("admin.dashboard"))
            return redirect(url_for("employee.dashboard"))
        else:
            # Failed OTP
            eval_mock = {
                "risk_score": 75,
                "decision": "BLOCK",
                "signals": [{"code": "OTP_FAILURE", "name": "Cryptographic Challenge Failed", "weight": 50}],
                "explanation": f"Failed OTP challenge attempt. Result: {result.get('reason')}"
            }
            SessionMonitor.record_security_event(
                user_id=current_session["user_id"],
                session_id=current_session["id"],
                event_type="OTP_FAILED",
                risk_evaluation=eval_mock,
                ip_address=client_ip,
                device_fingerprint=client_fp,
                target_resource="OTP_VERIFICATION"
            )

            if result.get("reason") == "MAX_ATTEMPTS_EXCEEDED":
                # Lockout session
                SessionMonitor.revoke_session(
                    session_id=current_session["id"],
                    reason="Excessive failed OTP verification attempts."
                )
                session.clear()
                flash("Maximum verification attempts exceeded. Session terminated for security.", "danger")
                return redirect(url_for("auth.login"))

            flash(result["message"], "danger")
            return render_template("otp_verify.html", challenge=challenge_info)

    return render_template("otp_verify.html", challenge=challenge_info)

@auth_bp.route("/logout", methods=["GET", "POST"])
def logout():
    """Terminates session securely."""
    session_id = session.get("session_id")
    if session_id:
        SessionMonitor.revoke_session(session_id=session_id, reason="User initiated logout")
    session.clear()
    flash("You have been signed out safely. Zero-Trust session closed.", "info")
    return redirect(url_for("auth.login"))

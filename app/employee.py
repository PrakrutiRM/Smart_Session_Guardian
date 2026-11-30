"""
Smart Session Guardian - Employee Dashboard & Cloud Vault (employee.py)

Provides:
- Employee security profile & active session diagnostics
- Device inventory management (enroll/revoke test devices)
- Historical authentication and security event log
- Protected Cloud Documents Vault with dynamic Zero-Trust sensitivity checks
"""

from flask import Blueprint, render_template, request, redirect, url_for, flash, g, jsonify, abort
from app.database import get_db
from app.auth import login_required, require_zero_trust
from app.session_monitor import SessionMonitor
from app.cloud_security import CloudSecurityAdapter

employee_bp = Blueprint("employee", __name__, url_prefix="/employee")

@employee_bp.route("/dashboard")
@login_required
@require_zero_trust(sensitivity="LOW")
def dashboard():
    """Main employee cybersecurity dashboard."""
    db = get_db()
    user_id = g.user["user_id"]
    session_id = g.session_id

    # 1. Fetch registered devices
    devices = db.execute("""
        SELECT * FROM devices
        WHERE user_id = ?
        ORDER BY last_seen_at DESC
    """, (user_id,)).fetchall()

    # 2. Fetch employee's security event history
    events = db.execute("""
        SELECT * FROM security_events
        WHERE user_id = ? AND is_simulation = 0
        ORDER BY created_at DESC
        LIMIT 15
    """, (user_id,)).fetchall()

    # 3. Fetch cloud documents catalog
    documents = db.execute("""
        SELECT * FROM cloud_documents
        ORDER BY CASE sensitivity_level
            WHEN 'CRITICAL' THEN 1
            WHEN 'HIGH' THEN 2
            WHEN 'MEDIUM' THEN 3
            WHEN 'LOW' THEN 4
        END
    """).fetchall()

    cloud_info = CloudSecurityAdapter.get_cloud_environment_info()

    return render_template(
        "employee_dashboard.html",
        user=g.user,
        devices=devices,
        events=events,
        documents=documents,
        latest_risk=getattr(g, "latest_risk", None),
        cloud_info=cloud_info
    )

@employee_bp.route("/devices/register", methods=["POST"])
@login_required
def enroll_device():
    """Enrolls a new trusted device into employee inventory."""
    user_id = g.user["user_id"]
    name = request.form.get("device_name", "").strip() or "Secondary Authorized Device"
    device_type = request.form.get("device_type", "Desktop")
    fingerprint = request.form.get("device_fingerprint", "").strip() or SessionMonitor.get_device_fingerprint()

    SessionMonitor.register_device(
        user_id=user_id,
        fingerprint=fingerprint,
        name=name,
        dev_type=device_type,
        browser=request.headers.get("User-Agent", "Browser")[:50],
        os="Manual Enrollment"
    )

    flash(f"Device '{name}' successfully registered and marked as trusted.", "success")
    return redirect(url_for("employee.dashboard"))

@employee_bp.route("/devices/revoke/<int:device_id>", methods=["POST"])
@login_required
def revoke_device(device_id):
    """Untrusts/revokes an enrolled device."""
    user_id = g.user["user_id"]
    success = SessionMonitor.revoke_device(user_id=user_id, device_id=device_id)
    if success:
        flash("Device trust revoked. Future access from this fingerprint will trigger risk challenges.", "info")
    else:
        flash("Unable to modify device. Device not found.", "warning")
    return redirect(url_for("employee.dashboard"))

@employee_bp.route("/document/<int:doc_id>")
@login_required
def access_document(doc_id):
    """
    Accesses a protected cloud document.
    Dynamically applies Zero-Trust policy based on document's sensitivity level.
    """
    db = get_db()
    doc = db.execute("SELECT * FROM cloud_documents WHERE id = ?", (doc_id,)).fetchone()
    if not doc:
        abort(404, description="Cloud Document not found.")

    sensitivity = doc["sensitivity_level"]

    # Wrap dynamic Zero-Trust evaluation for this specific sensitivity
    @require_zero_trust(sensitivity=sensitivity)
    def _inner_access():
        cloud_meta = CloudSecurityAdapter.fetch_cloud_document_metadata(doc["file_identifier"], sensitivity)
        return render_template(
            "document_view.html",
            doc=doc,
            user=g.user,
            evaluation=getattr(g, "latest_risk", None),
            cloud_meta=cloud_meta
        )

    return _inner_access()


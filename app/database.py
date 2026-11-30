import sqlite3
import os
import json
from flask import g, current_app
from werkzeug.security import generate_password_hash

def get_db():
    """Returns a database connection with dict-like row access and FK constraints enabled."""
    if 'db' not in g:
        db_path = current_app.config['DATABASE_PATH']
        # Ensure parent directory exists for file-based DBs
        if db_path != ":memory:":
            os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
            
        g.db = sqlite3.connect(db_path)
        g.db.row_factory = sqlite3.Row
        g.db.execute("PRAGMA foreign_keys = ON;")
    return g.db

def close_db(e=None):
    """Closes the active database connection if open."""
    db = g.pop('db', None)
    if db is not None:
        db.close()

def init_db(app):
    """Initializes the database schema and seeds initial data."""
    with app.app_context():
        db = get_db()
        schema_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'database', 'schema.sql')
        with open(schema_path, 'r', encoding='utf-8') as f:
            db.executescript(f.read())
        db.commit()
        seed_initial_data(db, app.config)

def seed_initial_data(db, config):
    """Seeds baseline administrators, employees, trusted devices, documents, and settings."""
    # 1. System Settings
    settings = [
        ('WEIGHT_UNKNOWN_DEVICE', str(config.get('WEIGHT_UNKNOWN_DEVICE', 30)), 'Risk weight for unfamiliar device fingerprint'),
        ('WEIGHT_UNUSUAL_IP', str(config.get('WEIGHT_UNUSUAL_IP', 25)), 'Risk weight for unexpected IP address change'),
        ('WEIGHT_SESSION_AGE', str(config.get('WEIGHT_SESSION_AGE', 15)), 'Risk weight for session exceeding age threshold'),
        ('WEIGHT_UNUSUAL_BEHAVIOR', str(config.get('WEIGHT_UNUSUAL_BEHAVIOR', 30)), 'Risk weight for burst requests or off-hours access'),
        ('WEIGHT_FAILED_ATTEMPTS', str(config.get('WEIGHT_FAILED_ATTEMPTS', 20)), 'Risk weight for prior failed logins within window'),
        ('WEIGHT_SENSITIVE_RESOURCE', str(config.get('WEIGHT_SENSITIVE_RESOURCE', 20)), 'Risk weight for high/critical cloud document access'),
        ('ALLOW_MAX_SCORE', str(config.get('ALLOW_MAX_SCORE', 29)), 'Upper bound risk score for immediate ALLOW'),
        ('VERIFY_MAX_SCORE', str(config.get('VERIFY_MAX_SCORE', 59)), 'Upper bound risk score for OTP VERIFY (above this is BLOCK)'),
        ('SESSION_AGE_WARNING_MINUTES', str(config.get('SESSION_AGE_WARNING_MINUTES', 45)), 'Session age in minutes before triggering age risk'),
    ]
    for key, val, desc in settings:
        db.execute("""
            INSERT OR IGNORE INTO system_settings (setting_key, setting_value, description)
            VALUES (?, ?, ?)
        """, (key, val, desc))

    # 2. Seed Users
    users = [
        ('admin@guardian.cloud', generate_password_hash('Admin@Guardian2026!'), 'SOC Admin (Zero-Trust Lead)', 'admin', 'Cybersecurity Ops'),
        ('alice.chen@guardian.cloud', generate_password_hash('Alice@Guardian2026!'), 'Alice Chen', 'employee', 'Cloud Architecture'),
        ('bob.miller@guardian.cloud', generate_password_hash('Bob@Guardian2026!'), 'Bob Miller', 'employee', 'Finance & Audit'),
    ]
    
    for email, pwd_hash, full_name, role, dept in users:
        db.execute("""
            INSERT OR IGNORE INTO users (email, password_hash, full_name, role, department)
            VALUES (?, ?, ?, ?, ?)
        """, (email, pwd_hash, full_name, role, dept))

    # Fetch user IDs
    alice = db.execute("SELECT id FROM users WHERE email = ?", ('alice.chen@guardian.cloud',)).fetchone()
    bob = db.execute("SELECT id FROM users WHERE email = ?", ('bob.miller@guardian.cloud',)).fetchone()

    # 3. Seed Trusted Devices
    if alice:
        alice_id = alice['id']
        db.execute("""
            INSERT OR IGNORE INTO devices (user_id, device_fingerprint, device_name, device_type, browser, os, is_trusted)
            VALUES (?, ?, ?, ?, ?, ?, 1)
        """, (alice_id, 'alice_work_macbook_fp98234', "Alice's Work MacBook Pro 16", 'Desktop', 'Chrome 128 / macOS', 'macOS 15.0'))
        db.execute("""
            INSERT OR IGNORE INTO devices (user_id, device_fingerprint, device_name, device_type, browser, os, is_trusted)
            VALUES (?, ?, ?, ?, ?, ?, 1)
        """, (alice_id, 'alice_pixel_phone_fp41029', "Alice's Corporate Pixel 9", 'Mobile', 'Chrome Mobile / Android', 'Android 15'))

    if bob:
        bob_id = bob['id']
        db.execute("""
            INSERT OR IGNORE INTO devices (user_id, device_fingerprint, device_name, device_type, browser, os, is_trusted)
            VALUES (?, ?, ?, ?, ?, ?, 1)
        """, (bob_id, 'bob_thinkpad_fp77123', "Bob's Work ThinkPad X1 Carbon", 'Desktop', 'Edge 128 / Windows', 'Windows 11 Enterprise'))

    # 4. Seed Protected Cloud Documents
    documents = [
        (
            "Q3 Financial Audits & Earnings Projections",
            "Financial",
            "HIGH",
            "DOC-FIN-2026-Q3",
            "Restricted quarterly revenue audits, offshore account holdings, and tax filing projections.",
            "Confidential Financial Summary: Q3 Net Operating Income: $42.8M (+18% YoY). Foreign tax credits filed with IRS under Schedule C-14. Auditor notes pending final partner sign-off."
        ),
        (
            "Production Kubernetes Cluster API Keys & Vault Config",
            "Infrastructure",
            "CRITICAL",
            "DOC-SEC-K8S-PROD",
            "Master private keys, HashiCorp Vault root tokens, and zero-trust service mesh mTLS certificates.",
            "ROOT ACCESS VAULT TOKEN: hvs.CAESIJ-SECRET-ZERO-TRUST-K8S-TOKEN-9941. Production clusters deployed in AWS us-east-1 and GCP europe-west1. Auto-rotation schedule: 30 days."
        ),
        (
            "Enterprise Customer Database PII Archive",
            "Customer Data",
            "HIGH",
            "DOC-PII-CUST-883",
            "Encrypted customer names, tax identification numbers, and contact credentials for Fortune 500 clients.",
            "Archive Manifest: 142,500 active enterprise accounts. Contains customer corporate emails, billing addresses, and payment transaction hashes. Access strictly logged."
        ),
        (
            "Guardian Cloud Security Architecture & Best Practices",
            "General",
            "LOW",
            "DOC-GEN-ARCH-001",
            "General company onboarding and standard cloud development guidelines for all employees.",
            "Standard Onboarding: All engineers must register their corporate devices, use adaptive MFA, and comply with continuous session verification policies. Public repository available."
        ),
    ]

    for title, cat, sens, file_id, desc, content in documents:
        db.execute("""
            INSERT OR IGNORE INTO cloud_documents (title, category, sensitivity_level, file_identifier, description, summary_content)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (title, cat, sens, file_id, desc, content))

    db.commit()

def query_db(query, args=(), one=False):
    """Convenience helper to query database and return dictionary rows."""
    cur = get_db().execute(query, args)
    rv = cur.fetchall()
    cur.close()
    return (rv[0] if rv else None) if one else rv

def execute_db(query, args=()):
    """Convenience helper to execute an insert/update/delete statement and commit."""
    db = get_db()
    cur = db.execute(query, args)
    db.commit()
    last_id = cur.lastrowid
    cur.close()
    return last_id

import os
from datetime import timedelta

BASE_DIR = os.path.abspath(os.path.dirname(__file__))

class Config:
    BASE_DIR = BASE_DIR
    SECRET_KEY = os.environ.get("GUARDIAN_SECRET_KEY", "super-secret-zero-trust-guardian-key-2026-xyz!")
    DATABASE_PATH = os.environ.get("GUARDIAN_DB_PATH", os.path.join(BASE_DIR, "database", "guardian.db"))
    
    # Session Security
    SESSION_COOKIE_NAME = "guardian_session"
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    SESSION_COOKIE_SECURE = False  # Set to True in production with TLS
    PERMANENT_SESSION_LIFETIME = timedelta(hours=2)
    
    # Risk Engine Default Weights (configurable)
    WEIGHT_UNKNOWN_DEVICE = 30
    WEIGHT_UNUSUAL_IP = 25
    WEIGHT_SESSION_AGE = 15
    WEIGHT_UNUSUAL_BEHAVIOR = 30
    WEIGHT_FAILED_ATTEMPTS = 20
    WEIGHT_SENSITIVE_RESOURCE = 20
    
    # Policy Thresholds
    ALLOW_MAX_SCORE = 29
    VERIFY_MAX_SCORE = 59  # 60+ is BLOCK
    
    # Continuous Monitoring Limits
    SESSION_AGE_WARNING_MINUTES = 45
    RAPID_REQUEST_WINDOW_SECONDS = 10
    RAPID_REQUEST_MAX_COUNT = 7
    
    # Adaptive OTP Parameters
    OTP_EXPIRY_SECONDS = 300  # 5 minutes
    OTP_MAX_ATTEMPTS = 3
    # In production & strict Zero-Trust, OTP is strictly sent out-of-band to the terminal/console.
    # Never exposed in the web dashboard or flash messages.
    SHOW_OTP_IN_FLASH = False
    
    # ML Models path
    ML_MODEL_PATH = os.path.join(BASE_DIR, "experiments", "isolation_forest.joblib")

class TestConfig(Config):
    TESTING = True
    DATABASE_PATH = ":memory:"
    WTF_CSRF_ENABLED = False


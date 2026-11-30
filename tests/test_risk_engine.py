"""
Unit Tests for Adaptive Risk Engine (risk_engine.py)
"""

import pytest
from app.risk_engine import AdaptiveRiskEngine

def test_baseline_clean_request_allows():
    engine = AdaptiveRiskEngine()
    context = {
        "is_device_known": True,
        "is_device_trusted": True,
        "device_changed_mid_session": False,
        "initial_ip": "192.168.1.10",
        "current_ip": "192.168.1.10",
        "is_ip_changed": False,
        "session_age_minutes": 10,
        "failed_login_count_recent": 0,
        "request_frequency_burst": False,
        "current_hour": 14,
        "is_off_hours": False,
        "target_resource_sensitivity": "LOW"
    }
    result = engine.evaluate(context)
    assert result["risk_score"] == 0
    assert result["decision"] == "ALLOW"
    assert len(result["signals"]) == 0
    assert "conforms to standard baseline" in result["explanation"]

def test_unknown_device_triggers_verify_otp():
    engine = AdaptiveRiskEngine()
    context = {
        "is_device_known": False,
        "is_device_trusted": False,
        "device_changed_mid_session": False,
        "initial_ip": "192.168.1.10",
        "current_ip": "192.168.1.10",
        "is_ip_changed": False,
        "session_age_minutes": 5,
        "failed_login_count_recent": 0,
        "request_frequency_burst": False,
        "current_hour": 14,
        "target_resource_sensitivity": "LOW"
    }
    result = engine.evaluate(context)
    # Unknown device = +30
    assert result["risk_score"] == 30
    assert result["decision"] == "VERIFY_OTP"
    assert any(s["code"] == "UNKNOWN_DEVICE" for s in result["signals"])
    assert "OTP challenge is required" in result["explanation"]

def test_multi_signal_threat_triggers_block():
    engine = AdaptiveRiskEngine()
    context = {
        "is_device_known": False,
        "is_device_trusted": False,
        "device_changed_mid_session": True, # +35
        "initial_ip": "192.168.1.10",
        "current_ip": "198.51.100.99",
        "is_ip_changed": True,              # +25
        "session_age_minutes": 12,
        "failed_login_count_recent": 0,
        "request_frequency_burst": False,
        "current_hour": 14,
        "target_resource_sensitivity": "CRITICAL" # +25
    }
    result = engine.evaluate(context)
    # 35 + 25 + 25 = 85
    assert result["risk_score"] == 85
    assert result["decision"] == "BLOCK"
    assert len(result["signals"]) == 3
    assert "Immediate block enforced" in result["explanation"]

def test_score_clamping_at_100():
    engine = AdaptiveRiskEngine()
    context = {
        "device_changed_mid_session": True, # +35
        "initial_ip": "1.1.1.1",
        "current_ip": "2.2.2.2",
        "is_ip_changed": True,              # +25
        "session_age_minutes": 90,           # +15
        "failed_login_count_recent": 5,     # +20
        "request_frequency_burst": True,     # +25
        "is_off_hours": True,               # +15
        "target_resource_sensitivity": "CRITICAL" # +25
    }
    result = engine.evaluate(context)
    assert result["risk_score"] == 100
    assert result["decision"] == "BLOCK"

def test_custom_configurable_weights():
    custom_weights = {"UNKNOWN_DEVICE": 50}
    custom_thresholds = {"ALLOW_MAX": 20, "VERIFY_MAX": 40}
    engine = AdaptiveRiskEngine(custom_weights=custom_weights, custom_thresholds=custom_thresholds)
    
    context = {
        "is_device_known": False,
        "is_device_trusted": False,
        "initial_ip": "1.1.1.1",
        "current_ip": "1.1.1.1",
        "is_ip_changed": False
    }
    result = engine.evaluate(context)
    assert result["risk_score"] == 50
    # Score 50 is above verify_max (40), so triggers BLOCK
    assert result["decision"] == "BLOCK"


"""
Smart Session Guardian - Adaptive Risk Engine (risk_engine.py)

Evaluates session and request security context in real-time, calculates
an explainable risk score (0-100), and outputs an actionable Zero-Trust decision:
- 0 to 29: ALLOW
- 30 to 59: VERIFY_OTP (Adaptive Multi-Factor Authentication Challenge)
- 60 to 100: BLOCK (Block protected request & log critical alert)
"""

import json
from datetime import datetime, timezone
from typing import Dict, Any, List

# Import ML Session Detector
try:
    from ml.ml_detector import ml_detector
except Exception:
    ml_detector = None

class RiskSignal:
    def __init__(self, code: str, name: str, weight: int, detail: str, category: str = "CONTEXT"):
        self.code = code
        self.name = name
        self.weight = weight
        self.detail = detail
        self.category = category

    def to_dict(self) -> Dict[str, Any]:
        return {
            "code": self.code,
            "name": self.name,
            "weight": self.weight,
            "detail": self.detail,
            "category": self.category
        }

class AdaptiveRiskEngine:
    """
    Explainable Adaptive Risk Engine implementing Zero-Trust principles.
    Weights and thresholds are dynamic and can be overridden by configuration or database settings.
    """

    DEFAULT_WEIGHTS = {
        "UNKNOWN_DEVICE": 30,
        "DEVICE_CHANGED_MID_SESSION": 35,
        "UNUSUAL_IP_CHANGE": 25,
        "SESSION_AGE_EXCEEDED": 15,
        "UNUSUAL_BEHAVIOR_BURST": 25,
        "UNUSUAL_BEHAVIOR_OFFHOURS": 15,
        "FAILED_LOGIN_HISTORY": 20,
        "SENSITIVE_RESOURCE_CRITICAL": 25,
        "SENSITIVE_RESOURCE_HIGH": 15,
        "CLOUD_DATACENTER_PROXY": 25,
        "ML_ISOLATION_FOREST_ANOMALY": 25,
        "ML_RANDOM_FOREST_SUSPICIOUS": 30,
    }

    DEFAULT_THRESHOLDS = {
        "ALLOW_MAX": 29,
        "VERIFY_MAX": 59,  # 60+ triggers BLOCK
        "SESSION_AGE_THRESHOLD_MINUTES": 45,
    }

    def __init__(self, custom_weights: Dict[str, int] = None, custom_thresholds: Dict[str, int] = None):
        self.weights = dict(self.DEFAULT_WEIGHTS)
        if custom_weights:
            self.weights.update(custom_weights)

        self.thresholds = dict(self.DEFAULT_THRESHOLDS)
        if custom_thresholds:
            self.thresholds.update(custom_thresholds)

    def evaluate(self, context: Dict[str, Any], apply_ml_fusion: bool = False) -> Dict[str, Any]:
        """
        Calculates risk score, triggers explainable signals, determines access decision,
        and provides natural language explanations and security recommendations.
        Seamlessly integrates machine learning telemetry (Isolation Forest & Random Forest).
        """
        signals: List[RiskSignal] = []
        raw_score = 0

        # 1. Device Context Evaluation
        is_device_known = context.get("is_device_known", True)
        is_device_trusted = context.get("is_device_trusted", True)
        device_changed_mid_session = context.get("device_changed_mid_session", False)

        if device_changed_mid_session:
            w = self.weights.get("DEVICE_CHANGED_MID_SESSION", 35)
            raw_score += w
            signals.append(RiskSignal(
                code="DEVICE_CHANGED_MID_SESSION",
                name="Mid-Session Device Identifier Mutated",
                weight=w,
                detail="Active session cookie was presented from a different device fingerprint than established at login.",
                category="DEVICE"
            ))
        elif not is_device_known or not is_device_trusted:
            w = self.weights.get("UNKNOWN_DEVICE", 30)
            raw_score += w
            signals.append(RiskSignal(
                code="UNKNOWN_DEVICE",
                name="Unrecognized / Untrusted Device",
                weight=w,
                detail=f"Device fingerprint '{context.get('device_fingerprint', 'unknown')[:16]}...' is not in the employee's registered trusted devices.",
                category="DEVICE"
            ))

        # 2. IP & Network Context Evaluation
        ip_changed = context.get("is_ip_changed", False)
        initial_ip = context.get("initial_ip")
        current_ip = context.get("current_ip")
        if ip_changed and initial_ip != current_ip:
            w = self.weights.get("UNUSUAL_IP_CHANGE", 25)
            raw_score += w
            signals.append(RiskSignal(
                code="UNUSUAL_IP_CHANGE",
                name="Mid-Session Network IP Mutated",
                weight=w,
                detail=f"Egress IP transitioned from initial '{initial_ip}' to current '{current_ip}' during active session.",
                category="NETWORK"
            ))

        # Cloud Datacenter / Proxy Threat Evaluation
        is_cloud_proxy = context.get("is_cloud_proxy", False)
        if is_cloud_proxy:
            w = self.weights.get("CLOUD_DATACENTER_PROXY", 25)
            raw_score += w
            asn = context.get("asn_provider", "Cloud Hosting Subnet")
            signals.append(RiskSignal(
                code="CLOUD_DATACENTER_PROXY",
                name="Cloud Datacenter / Proxy Threat",
                weight=w,
                detail=f"Connection routed through cloud hosting infrastructure ({asn}), characteristic of automated botnets or proxy tunnels.",
                category="CLOUD_SECURITY"
            ))

        # 3. Session Age Evaluation
        session_age_minutes = context.get("session_age_minutes", 0)
        age_limit = self.thresholds.get("SESSION_AGE_THRESHOLD_MINUTES", 45)
        if session_age_minutes > age_limit:
            w = self.weights.get("SESSION_AGE_EXCEEDED", 15)
            raw_score += w
            signals.append(RiskSignal(
                code="SESSION_AGE_EXCEEDED",
                name="Session Age Exceeded Threshold",
                weight=w,
                detail=f"Current session has been active for {int(session_age_minutes)}m without full re-authentication (configured threshold: {age_limit}m).",
                category="TEMPORAL"
            ))

        # 4. Behavioral Access Patterns (Burst / Rapid Requests)
        rapid_requests = context.get("request_frequency_burst", False)
        if rapid_requests:
            w = self.weights.get("UNUSUAL_BEHAVIOR_BURST", 25)
            raw_score += w
            signals.append(RiskSignal(
                code="UNUSUAL_BEHAVIOR_BURST",
                name="Abnormal Request Frequency Burst",
                weight=w,
                detail="High request velocity detected within a short sliding window, indicative of automated scraping or credential brute force.",
                category="BEHAVIOR"
            ))

        # 5. Temporal Anomaly (Off-hours access e.g., 01:00 AM - 05:00 AM)
        is_off_hours = context.get("is_off_hours", False)
        hour = context.get("current_hour", None)
        if is_off_hours or (hour is not None and (hour < 5 or hour >= 23)):
            w = self.weights.get("UNUSUAL_BEHAVIOR_OFFHOURS", 15)
            raw_score += w
            signals.append(RiskSignal(
                code="UNUSUAL_BEHAVIOR_OFFHOURS",
                name="Off-Hours Anomalous Access",
                weight=w,
                detail=f"Access requested outside normal operating hours ({hour if hour is not None else 0:02d}:00 local time).",
                category="BEHAVIOR"
            ))

        # 6. Prior Failed Authentication Attempts (Brute Force Proximity)
        failed_count = context.get("failed_login_count_recent", 0)
        if failed_count >= 3:
            w = self.weights.get("FAILED_LOGIN_HISTORY", 20)
            raw_score += w
            signals.append(RiskSignal(
                code="FAILED_LOGIN_HISTORY",
                name="Recent Failed Authentication Anomalies",
                weight=w,
                detail=f"{failed_count} unsuccessful login attempts logged for this account/IP in the preceding 15-minute window.",
                category="HISTORY"
            ))

        # 7. Sensitive Resource Risk Amplification
        resource_sensitivity = context.get("target_resource_sensitivity", "LOW")
        if resource_sensitivity == "CRITICAL":
            w = self.weights.get("SENSITIVE_RESOURCE_CRITICAL", 25)
            raw_score += w
            signals.append(RiskSignal(
                code="SENSITIVE_RESOURCE_CRITICAL",
                name="Critical Cloud Asset Access",
                weight=w,
                detail="Request attempts to read or export mission-critical cloud infrastructure keys or root credentials.",
                category="ASSET"
            ))
        elif resource_sensitivity == "HIGH":
            w = self.weights.get("SENSITIVE_RESOURCE_HIGH", 15)
            raw_score += w
            signals.append(RiskSignal(
                code="SENSITIVE_RESOURCE_HIGH",
                name="High-Sensitivity Document Access",
                weight=w,
                detail="Request targets confidential corporate financial records or customer PII datasets.",
                category="ASSET"
            ))

        # 8. Machine Learning Telemetry Integration
        ml_telemetry = None
        ml_is_anomaly = False
        if ml_detector is not None:
            # Map context to ML feature vector
            login_h = int(context.get("current_hour", 13) if context.get("current_hour") is not None else 13)
            ip_chg = 1 if context.get("is_ip_changed", False) else 0
            dev_chg = 1 if context.get("device_changed_mid_session", False) else 0
            new_dev = 0 if (context.get("is_device_known", True) and context.get("is_device_trusted", True)) else 1
            sess_dur = float(context.get("session_age_minutes", 15.0))
            failed_log = int(context.get("failed_login_count_recent", 0))
            num_reqs = int(context.get("request_count", 150 if rapid_requests else 25))
            req_freq = float(context.get("request_frequency", 12.0 if rapid_requests else 1.5))
            
            sens_map = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}
            sens_val = sens_map.get(str(resource_sensitivity).upper(), 0)

            dev_score = context.get("behaviour_deviation")
            if dev_score is None:
                if dev_chg or (ip_chg and new_dev):
                    dev_score = 0.90
                elif rapid_requests or failed_log >= 3:
                    dev_score = 0.75
                elif new_dev or ip_chg:
                    dev_score = 0.35
                else:
                    dev_score = 0.05

            ml_features = {
                "login_hour": login_h,
                "ip_address_change": ip_chg,
                "device_change": dev_chg,
                "new_device_status": new_dev,
                "session_duration": sess_dur,
                "failed_login_attempts": failed_log,
                "number_of_requests": num_reqs,
                "resource_access_frequency": req_freq,
                "sensitive_resource_access": sens_val,
                "behaviour_deviation": float(dev_score)
            }
            try:
                ml_telemetry = ml_detector.predict_session(ml_features)
                ml_is_anomaly = ml_telemetry.get("is_anomaly", False) or ml_telemetry.get("is_suspicious", False)
            except Exception:
                ml_telemetry = None
                ml_is_anomaly = False

        # Score Fusion Logic
        use_fusion = apply_ml_fusion or context.get("use_ml_fusion", False)
        if use_fusion and ml_telemetry is not None:
            rf_prob = ml_telemetry.get("rf_suspicious_prob", 0.0)
            iso_score = ml_telemetry.get("iso_forest_score", 0.0)
            # Weighted fusion: 40% Rule-based + 35% Random Forest + 25% Isolation Forest
            fused = 0.40 * raw_score + 0.35 * (rf_prob * 100.0) + 0.25 * (iso_score * 100.0)
            if raw_score >= 60 or rf_prob >= 0.85:
                fused = max(fused, 65.0) # Enforce Zero-Trust BLOCK on severe threats
            final_score = int(max(0, min(100, round(fused))))
        else:
            final_score = max(0, min(100, raw_score))

        # Decision Policy Logic
        allow_max = self.thresholds.get("ALLOW_MAX", 29)
        verify_max = self.thresholds.get("VERIFY_MAX", 59)

        if final_score <= allow_max:
            decision = "ALLOW"
            action = "Grant seamless access; continuous passive monitoring active."
        elif final_score <= verify_max:
            decision = "VERIFY_OTP"
            action = "Enforce step-up Multi-Factor Authentication (OTP challenge) before permitting access to requested resource."
        else:
            decision = "BLOCK"
            action = "Terminate access immediately, quarantine active session, and generate high-priority SOC alert."

        # Explainability Synthesis
        explanation = self._generate_explanation(signals, final_score, decision, ml_telemetry)

        return {
            "risk_score": final_score,
            "rule_score": raw_score,
            "decision": decision,
            "signals": [s.to_dict() for s in signals],
            "explanation": explanation,
            "recommended_action": action,
            "evaluated_at": datetime.now(timezone.utc).isoformat(),
            "policy_thresholds": {
                "allow_max": allow_max,
                "verify_max": verify_max
            },
            "ml_telemetry": ml_telemetry,
            "ml_risk_score": ml_telemetry.get("ml_risk_score", 0) if ml_telemetry else 0,
            "ml_is_anomaly": ml_is_anomaly
        }

    def evaluate_ml(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """Convenience method for evaluating session risk using full ML score fusion."""
        return self.evaluate(context, apply_ml_fusion=True)

    def _generate_explanation(self, signals: List[RiskSignal], score: int, decision: str, ml_telemetry: Dict[str, Any] = None) -> str:
        """Constructs human-understandable, audit-ready reasoning for the decision."""
        if not signals:
            base_exp = "Session context conforms to standard baseline: familiar device, consistent IP network, and normal activity velocity."
        else:
            factor_names = [f"'{s.name}' (+{s.weight})" for s in signals]
            joined_factors = ", ".join(factor_names)
            if decision == "BLOCK":
                base_exp = (
                    f"High-Risk Alert (Score: {score}/100): Request flagged due to cumulative high-threat signals: {joined_factors}. "
                    "The confidence threshold for automated trust is severely breached. Immediate block enforced to prevent session hijacking."
                )
            elif decision == "VERIFY_OTP":
                base_exp = (
                    f"Elevated Risk Warning (Score: {score}/100): Context anomaly detected due to {joined_factors}. "
                    "Per Zero-Trust policy, access cannot proceed without step-up verification. An OTP challenge is required."
                )
            else:
                base_exp = (
                    f"Low-Level Deviations Detected (Score: {score}/100): Minor anomalies recorded ({joined_factors}), "
                    "but cumulative score remains within acceptable tolerance. Access permitted under continuous surveillance."
                )

        if ml_telemetry and ml_telemetry.get("is_ready"):
            if ml_telemetry.get("is_anomaly") or ml_telemetry.get("rf_suspicious_prob", 0.0) >= 0.50:
                base_exp += f" [ML Engine: {ml_telemetry.get('explanation', '')}]"

        return base_exp

# Singleton instance
risk_engine = AdaptiveRiskEngine()

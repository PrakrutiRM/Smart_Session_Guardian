"""
Smart Session Guardian - Research Benchmark & Evaluation Engine (evaluate.py)

Compares:
1. Traditional Fixed MFA (Static policy: challenges every login, ignores continuous session risk)
2. Adaptive Zero-Trust Risk Engine (Smart Session Guardian: continuous scoring, step-up MFA, auto-block)
3. Machine Learning (Isolation Forest Anomaly Detection)
4. Hybrid Zero-Trust Ensemble (Rule-based weights + ML Anomaly score)

Calculates:
- Precision
- Recall (Detection Rate)
- F1-Score
- False Positive Rate (FPR)
- Detection Rate (True Positive Rate)
- OTP Challenge Rate (% user friction)
- Average Decision Latency (ms)
- Number of Suspicious Requests Blocked
"""

import os
import time
import joblib
import pandas as pd
import numpy as np
from app.risk_engine import AdaptiveRiskEngine
from experiments.generate_data import generate_session_dataset

FEATURE_COLS = [
    "hour_of_day",
    "device_is_known",
    "device_changed_mid_session",
    "ip_changed",
    "session_age_minutes",
    "failed_logins_recent",
    "request_rate",
    "resource_sensitivity"
]

def run_benchmark(dataset_df=None, num_samples=400):
    """
    Executes identical test vectors across all 4 authentication architectures
    and computes full research security metrics.
    """
    if dataset_df is None:
        dataset_df = generate_session_dataset(num_samples=num_samples, seed=101)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "isolation_forest.joblib")

    ml_model = None
    if os.path.exists(model_path):
        try:
            bundle = joblib.load(model_path)
            ml_model = bundle.get("model")
        except Exception:
            ml_model = None

    rule_engine = AdaptiveRiskEngine()

    results = {
        "Traditional Fixed MFA": {
            "TP": 0, "FP": 0, "TN": 0, "FN": 0,
            "challenges": 0, "blocks": 0, "total_time_ms": 0.0
        },
        "Adaptive Zero-Trust Engine": {
            "TP": 0, "FP": 0, "TN": 0, "FN": 0,
            "challenges": 0, "blocks": 0, "total_time_ms": 0.0
        },
        "ML Isolation Forest": {
            "TP": 0, "FP": 0, "TN": 0, "FN": 0,
            "challenges": 0, "blocks": 0, "total_time_ms": 0.0
        },
        "Hybrid Adaptive + ML": {
            "TP": 0, "FP": 0, "TN": 0, "FN": 0,
            "challenges": 0, "blocks": 0, "total_time_ms": 0.0
        }
    }

    n = len(dataset_df)
    detailed_records = []

    for idx, row in dataset_df.iterrows():
        is_malicious = int(row["is_malicious"])

        # Construct context
        context = {
            "user_id": int(row["user_id"]),
            "session_id": f"bench-sess-{idx}",
            "device_fingerprint": "bench-fp",
            "is_device_known": bool(row["device_is_known"]),
            "is_device_trusted": bool(row["device_is_known"]),
            "device_changed_mid_session": bool(row["device_changed_mid_session"]),
            "initial_ip": "192.168.1.10",
            "current_ip": "203.0.113.50" if row["ip_changed"] else "192.168.1.10",
            "is_ip_changed": bool(row["ip_changed"]),
            "session_age_minutes": float(row["session_age_minutes"]),
            "failed_login_count_recent": int(row["failed_logins_recent"]),
            "request_frequency_burst": bool(row["request_rate"] > 5.0),
            "current_hour": int(row["hour_of_day"]),
            "is_off_hours": (row["hour_of_day"] < 5 or row["hour_of_day"] >= 23),
            "target_resource_sensitivity": ["LOW", "MEDIUM", "HIGH", "CRITICAL"][int(row["resource_sensitivity"])]
        }

        # -------------------------------------------------------------
        # 1. Traditional Fixed MFA Policy:
        # Prompt OTP on 100% of logins. No continuous zero-trust evaluation.
        # Unable to detect mid-session hijack or rapid data exfiltration!
        # -------------------------------------------------------------
        t0 = time.perf_counter()
        # Traditional MFA only challenges at initial session start (age < 5 mins) and cannot block mid-session threats
        fixed_challenges = 1 if row["session_age_minutes"] < 5 else 0
        # Fixed MFA has no concept of blocking active sessions:
        fixed_detected = 1 if (fixed_challenges and is_malicious) else 0
        fixed_blocked = 0
        t1 = time.perf_counter()
        results["Traditional Fixed MFA"]["total_time_ms"] += (t1 - t0) * 1000

        if fixed_challenges:
            results["Traditional Fixed MFA"]["challenges"] += 1
        
        # Classification for Fixed MFA:
        # If malicious occurred after login (age >= 5), Fixed MFA misses it (FN)!
        # If normal session logged in, it was unnecessarily challenged (FP on friction).
        if is_malicious == 1:
            if fixed_detected == 1:
                results["Traditional Fixed MFA"]["TP"] += 1
            else:
                results["Traditional Fixed MFA"]["FN"] += 1
        else:
            if fixed_challenges == 1:
                results["Traditional Fixed MFA"]["FP"] += 1
            else:
                results["Traditional Fixed MFA"]["TN"] += 1

        # -------------------------------------------------------------
        # 2. Adaptive Zero-Trust Risk Engine
        # Continuous real-time scoring (0-29 Allow, 30-59 Verify, 60-100 Block)
        # -------------------------------------------------------------
        t0 = time.perf_counter()
        adaptive_eval = rule_engine.evaluate(context)
        t1 = time.perf_counter()
        results["Adaptive Zero-Trust Engine"]["total_time_ms"] += (t1 - t0) * 1000

        adaptive_dec = adaptive_eval["decision"]
        adaptive_score = adaptive_eval["risk_score"]

        if adaptive_dec == "VERIFY_OTP":
            results["Adaptive Zero-Trust Engine"]["challenges"] += 1
        elif adaptive_dec == "BLOCK":
            results["Adaptive Zero-Trust Engine"]["blocks"] += 1

        # Detected = challenged or blocked
        adaptive_flagged = 1 if adaptive_dec in ("VERIFY_OTP", "BLOCK") else 0
        if is_malicious == 1:
            if adaptive_flagged == 1:
                results["Adaptive Zero-Trust Engine"]["TP"] += 1
            else:
                results["Adaptive Zero-Trust Engine"]["FN"] += 1
        else:
            if adaptive_flagged == 1:
                results["Adaptive Zero-Trust Engine"]["FP"] += 1
            else:
                results["Adaptive Zero-Trust Engine"]["TN"] += 1

        # -------------------------------------------------------------
        # 3. Machine Learning (Isolation Forest)
        # -------------------------------------------------------------
        ml_flagged = 0
        if ml_model is not None:
            t0 = time.perf_counter()
            feat_df = pd.DataFrame([[row[c] for c in FEATURE_COLS]], columns=FEATURE_COLS)
            ml_pred = ml_model.predict(feat_df)[0]
            ml_flagged = 1 if ml_pred == -1 else 0
            t1 = time.perf_counter()
            results["ML Isolation Forest"]["total_time_ms"] += (t1 - t0) * 1000
        else:
            # Fallback heuristic if model not trained yet
            ml_flagged = 1 if (row["device_is_known"] == 0 and row["ip_changed"] == 1) else 0

        if ml_flagged:
            results["ML Isolation Forest"]["challenges"] += 1
        if is_malicious == 1:
            if ml_flagged == 1:
                results["ML Isolation Forest"]["TP"] += 1
            else:
                results["ML Isolation Forest"]["FN"] += 1
        else:
            if ml_flagged == 1:
                results["ML Isolation Forest"]["FP"] += 1
            else:
                results["ML Isolation Forest"]["TN"] += 1

        # -------------------------------------------------------------
        # 4. Hybrid Adaptive + ML Ensemble
        # Combines explainable rules with ML anomaly boost (+15 if ML flags)
        # -------------------------------------------------------------
        t0 = time.perf_counter()
        hybrid_score = adaptive_score + (15 if ml_flagged else 0)
        hybrid_score = min(100, hybrid_score)
        if hybrid_score <= 29:
            hybrid_dec = "ALLOW"
        elif hybrid_score <= 59:
            hybrid_dec = "VERIFY_OTP"
            results["Hybrid Adaptive + ML"]["challenges"] += 1
        else:
            hybrid_dec = "BLOCK"
            results["Hybrid Adaptive + ML"]["blocks"] += 1
        t1 = time.perf_counter()
        results["Hybrid Adaptive + ML"]["total_time_ms"] += (t1 - t0) * 1000

        hybrid_flagged = 1 if hybrid_dec in ("VERIFY_OTP", "BLOCK") else 0
        if is_malicious == 1:
            if hybrid_flagged == 1:
                results["Hybrid Adaptive + ML"]["TP"] += 1
            else:
                results["Hybrid Adaptive + ML"]["FN"] += 1
        else:
            if hybrid_flagged == 1:
                results["Hybrid Adaptive + ML"]["FP"] += 1
            else:
                results["Hybrid Adaptive + ML"]["TN"] += 1

        detailed_records.append({
            "sample_id": idx + 1,
            "is_malicious": is_malicious,
            "fixed_mfa_challenge": fixed_challenges,
            "adaptive_score": adaptive_score,
            "adaptive_decision": adaptive_dec,
            "ml_anomaly_flag": ml_flagged,
            "hybrid_decision": hybrid_dec
        })

    # Compute Final Academic Metrics
    summary_metrics = []
    for model_name, m in results.items():
        tp = m["TP"]
        fp = m["FP"]
        tn = m["TN"]
        fn = m["FN"]

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        detection_rate = recall
        challenge_rate = m["challenges"] / n if n > 0 else 0.0
        avg_latency_ms = m["total_time_ms"] / n if n > 0 else 0.0

        summary_metrics.append({
            "Model": model_name,
            "Precision": round(precision, 4),
            "Recall": round(recall, 4),
            "F1_Score": round(f1, 4),
            "False_Positive_Rate": round(fpr, 4),
            "Detection_Rate": round(detection_rate, 4),
            "OTP_Challenge_Rate": round(challenge_rate, 4),
            "Avg_Latency_ms": round(avg_latency_ms, 3),
            "Suspicious_Blocked": m["blocks"],
            "True_Positives": tp,
            "False_Positives": fp,
            "True_Negatives": tn,
            "False_Negatives": fn,
            "Total_Samples": n
        })

    summary_df = pd.DataFrame(summary_metrics)
    csv_out = os.path.join(base_dir, "benchmark_results.csv")
    summary_df.to_csv(csv_out, index=False)
    print(f"Benchmark completed successfully! Results written to {csv_out}")
    print(summary_df[["Model", "Precision", "Recall", "F1_Score", "False_Positive_Rate", "OTP_Challenge_Rate", "Suspicious_Blocked"]])

    return {
        "summary": summary_metrics,
        "total_samples": n,
        "csv_path": csv_out
    }

if __name__ == "__main__":
    run_benchmark(num_samples=500)

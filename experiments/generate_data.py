"""
Smart Session Guardian - Synthetic Telemetry Generator (generate_data.py)

Generates a realistic, multi-dimensional session activity dataset for
evaluating Adaptive Risk-Based Authentication vs Fixed MFA and training
Machine Learning Anomaly Detectors (Isolation Forest).

Ensures realistic distributions:
- Normal office hours (08:00 - 18:00), known devices, static IPs, low request rates.
- Malicious/anomalous sessions: off-hours, IP changes, foreign devices, burst traffic, critical assets.
"""

import os
import random
import numpy as np
import pandas as pd

def generate_session_dataset(num_samples: int = 1200, seed: int = 42) -> pd.DataFrame:
    np.random.seed(seed)
    random.seed(seed)

    records = []
    
    # 85% normal baseline traffic, 15% suspicious/malicious traffic
    for i in range(num_samples):
        user_id = random.randint(1, 40)
        is_attack = 1 if (random.random() < 0.18) else 0

        if is_attack == 0:
            # Normal employee behavior
            hour = int(np.clip(np.random.normal(13, 3), 7, 21)) # normal working hours
            device_is_known = 1 if random.random() < 0.94 else 0
            device_changed_mid_session = 0 if random.random() < 0.98 else 1
            ip_changed = 0 if random.random() < 0.95 else 1
            session_age_minutes = max(1.0, float(np.random.exponential(25)))
            failed_logins_recent = np.random.choice([0, 1, 2], p=[0.90, 0.08, 0.02])
            request_rate = max(0.1, float(np.random.normal(1.2, 0.5))) # requests per 5s
            resource_sensitivity = np.random.choice([0, 1, 2, 3], p=[0.60, 0.25, 0.12, 0.03]) # 0=LOW, 3=CRITICAL
            label = 0
        else:
            # Adversarial / Anomalous activity (session hijacking, brute force, credential stuffing, exfiltration)
            attack_type = random.choice(["hijack", "brute_force", "exfiltration", "offhours_probe"])
            if attack_type == "hijack":
                hour = random.choice(list(range(0, 7)) + list(range(21, 24)))
                device_is_known = 0
                device_changed_mid_session = 1
                ip_changed = 1
                session_age_minutes = float(np.random.uniform(50, 140))
                failed_logins_recent = random.randint(0, 2)
                request_rate = float(np.random.uniform(3.0, 8.0))
                resource_sensitivity = random.choice([2, 3])
            elif attack_type == "brute_force":
                hour = random.randint(0, 23)
                device_is_known = 0
                device_changed_mid_session = 0
                ip_changed = random.choice([0, 1])
                session_age_minutes = float(np.random.uniform(1, 10))
                failed_logins_recent = random.randint(3, 7)
                request_rate = float(np.random.uniform(5.0, 15.0))
                resource_sensitivity = random.choice([0, 1])
            elif attack_type == "exfiltration":
                hour = random.randint(8, 22)
                device_is_known = random.choice([0, 1])
                device_changed_mid_session = 0
                ip_changed = random.choice([0, 1])
                session_age_minutes = float(np.random.uniform(15, 60))
                failed_logins_recent = 0
                request_rate = float(np.random.uniform(7.0, 20.0)) # rapid scraping
                resource_sensitivity = 3 # CRITICAL
            else: # offhours_probe
                hour = random.choice([1, 2, 3, 4])
                device_is_known = 0
                device_changed_mid_session = 0
                ip_changed = 1
                session_age_minutes = float(np.random.uniform(20, 80))
                failed_logins_recent = random.randint(1, 4)
                request_rate = float(np.random.uniform(1.0, 4.0))
                resource_sensitivity = random.choice([1, 2])
            label = 1

        records.append({
            "sample_id": i + 1,
            "user_id": user_id,
            "hour_of_day": hour,
            "device_is_known": device_is_known,
            "device_changed_mid_session": device_changed_mid_session,
            "ip_changed": ip_changed,
            "session_age_minutes": round(session_age_minutes, 2),
            "failed_logins_recent": int(failed_logins_recent),
            "request_rate": round(request_rate, 2),
            "resource_sensitivity": int(resource_sensitivity),
            "is_malicious": label
        })

    df = pd.DataFrame(records)
    return df

if __name__ == "__main__":
    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(out_dir, "session_telemetry_dataset.csv")
    df = generate_session_dataset(1200)
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df)} samples successfully at {out_path}.")
    print(f"Malicious samples: {df['is_malicious'].sum()} ({df['is_malicious'].mean()*100:.1f}%)")


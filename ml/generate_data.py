"""
Smart Session Guardian - Synthetic Telemetry Dataset Generator (ml/generate_data.py)

Generates a high-fidelity synthetic dataset of 6,000 employee session records
for Zero-Trust adaptive authentication and machine learning anomaly detection.

Features Generated (12 total):
1.  employee_id               : Identifier of the employee (EMP-1001 to EMP-1100)
2.  login_hour                : Hour of day when session was established (0-23)
3.  ip_address_change         : Binary flag (0 or 1) indicating IP change mid-session
4.  device_change             : Binary flag (0 or 1) indicating device fingerprint mutation mid-session
5.  new_device_status         : Binary flag (0 or 1) indicating login from unregistered device
6.  session_duration          : Duration of session in minutes
7.  failed_login_attempts     : Number of failed authentication attempts prior to session
8.  number_of_requests        : Total HTTP requests made in the session
9.  resource_access_frequency : Average requests per minute (number_of_requests / session_duration)
10. sensitive_resource_access : Ordinal level (0=Public/None, 1=Low, 2=Medium, 3=Critical)
11. behaviour_deviation       : Continuous behavioral deviation score (0.00 to 1.00)
12. activity_label            : Binary target (0 = Normal, 1 = Suspicious)

Generates realistic behavioral profiles across 100 enterprise employees,
incorporating legitimate enterprise patterns as well as 4 adversarial archetypes:
- Credential Stuffing & Brute Force
- Session Hijacking & Cookie Theft
- Insider Threat & Rapid Data Exfiltration
- Off-Hours Reconnaissance Probe
"""

import os
import random
import numpy as np
import pandas as pd

def generate_session_dataset(num_records: int = 6000, seed: int = 42) -> pd.DataFrame:
    """
    Generates a realistic synthetic session telemetry dataset with a fixed random seed.
    """
    np.random.seed(seed)
    random.seed(seed)

    # 100 distinct enterprise employee identities
    num_employees = 100
    employee_pool = [f"EMP-{1000 + i}" for i in range(1, num_employees + 1)]

    records = []
    
    # Target distribution: ~82% Normal (0) and ~18% Suspicious (1)
    target_suspicious_ratio = 0.18

    for i in range(num_records):
        emp_id = random.choice(employee_pool)
        is_suspicious = 1 if (random.random() < target_suspicious_ratio) else 0

        if is_suspicious == 0:
            # -------------------------------------------------------------
            # NORMAL ENTERPRISE SESSION BEHAVIOR
            # -------------------------------------------------------------
            # Normal working hours: 08:00 - 18:00 (Gaussian centered at 13:00)
            login_hour = int(np.clip(np.random.normal(loc=13.0, scale=2.8), 7, 21))
            
            # Stable network and device
            ip_address_change = 1 if (random.random() < 0.04) else 0
            device_change = 1 if (random.random() < 0.01) else 0
            new_device_status = 1 if (random.random() < 0.05) else 0
            
            # Typical business workflow session duration (minutes)
            session_duration = max(3.0, float(np.random.gamma(shape=3.5, scale=10.0))) # avg ~35 min
            session_duration = min(session_duration, 240.0)
            
            # Low or zero failed login attempts
            failed_login_attempts = int(np.random.choice([0, 1, 2], p=[0.92, 0.06, 0.02]))
            
            # Normal request volume
            number_of_requests = int(np.clip(np.random.normal(loc=session_duration * 1.4, scale=12.0), 5, 250))
            
            # Normal request frequency (requests per minute)
            resource_access_frequency = round(number_of_requests / max(session_duration, 1.0), 2)
            
            # Resource sensitivity: predominantly public (0) or low (1), rarely critical (3)
            sensitive_resource_access = int(np.random.choice([0, 1, 2, 3], p=[0.65, 0.25, 0.08, 0.02]))
            
            # Low behavioral deviation score (0.02 - 0.28)
            behaviour_deviation = round(float(np.clip(np.random.beta(a=1.5, b=9.0), 0.02, 0.35)), 4)
            activity_label = 0

        else:
            # -------------------------------------------------------------
            # SUSPICIOUS / ADVERSARIAL ACTIVITY
            # -------------------------------------------------------------
            attack_vector = random.choice(["hijack", "brute_force", "exfiltration", "offhours_probe"])

            if attack_vector == "hijack":
                # Stolen session token or cookie replay from foreign device & IP
                login_hour = random.choice(list(range(0, 7)) + list(range(20, 24)))
                ip_address_change = 1
                device_change = 1
                new_device_status = 1
                session_duration = float(np.random.uniform(40.0, 180.0))
                failed_login_attempts = random.randint(0, 1)
                number_of_requests = int(np.random.uniform(120, 450))
                resource_access_frequency = round(number_of_requests / session_duration, 2)
                sensitive_resource_access = int(random.choice([2, 3])) # Target critical assets
                behaviour_deviation = round(float(np.random.uniform(0.68, 0.98)), 4)

            elif attack_vector == "brute_force":
                # Automated password spraying or credential stuffing
                login_hour = random.randint(0, 23)
                ip_address_change = int(random.choice([0, 1]))
                device_change = 0
                new_device_status = 1
                session_duration = float(np.random.uniform(1.0, 8.0)) # Rapid automated bursts
                failed_login_attempts = random.randint(3, 9)
                number_of_requests = int(np.random.uniform(30, 120))
                resource_access_frequency = round(number_of_requests / session_duration, 2) # high velocity
                sensitive_resource_access = int(random.choice([0, 1]))
                behaviour_deviation = round(float(np.random.uniform(0.72, 0.96)), 4)

            elif attack_vector == "exfiltration":
                # Insider threat or compromised account downloading bulk sensitive data
                login_hour = random.randint(7, 22)
                ip_address_change = int(np.random.choice([0, 1], p=[0.7, 0.3]))
                device_change = 0
                new_device_status = int(np.random.choice([0, 1], p=[0.6, 0.4]))
                session_duration = float(np.random.uniform(15.0, 60.0))
                failed_login_attempts = 0
                number_of_requests = int(np.random.uniform(350, 950)) # Massive automated scraping
                resource_access_frequency = round(number_of_requests / session_duration, 2) # Extremely high req/min
                sensitive_resource_access = 3 # CRITICAL confidential data
                behaviour_deviation = round(float(np.random.uniform(0.75, 0.99)), 4)

            else: # "offhours_probe"
                # Reconnaissance probing at odd hours (1am - 4am)
                login_hour = random.choice([1, 2, 3, 4, 5])
                ip_address_change = 1
                device_change = 0
                new_device_status = 1
                session_duration = float(np.random.uniform(10.0, 50.0))
                failed_login_attempts = random.randint(1, 3)
                number_of_requests = int(np.random.uniform(40, 150))
                resource_access_frequency = round(number_of_requests / session_duration, 2)
                sensitive_resource_access = int(random.choice([1, 2]))
                behaviour_deviation = round(float(np.random.uniform(0.55, 0.85)), 4)

            activity_label = 1

        records.append({
            "employee_id": emp_id,
            "login_hour": int(login_hour),
            "ip_address_change": int(ip_address_change),
            "device_change": int(device_change),
            "new_device_status": int(new_device_status),
            "session_duration": round(float(session_duration), 2),
            "failed_login_attempts": int(failed_login_attempts),
            "number_of_requests": int(number_of_requests),
            "resource_access_frequency": round(float(resource_access_frequency), 2),
            "sensitive_resource_access": int(sensitive_resource_access),
            "behaviour_deviation": round(float(behaviour_deviation), 4),
            "activity_label": int(activity_label)
        })

    df = pd.DataFrame(records)
    return df

def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "data")
    os.makedirs(data_dir, exist_ok=True)
    
    out_csv = os.path.join(data_dir, "session_dataset.csv")
    print(f"[*] Generating 6,000 synthetic employee session records (Seed=42)...")
    
    df = generate_session_dataset(num_records=6000, seed=42)
    df.to_csv(out_csv, index=False)
    
    print(f"[+] Dataset successfully created at: {out_csv}")
    print(f"    - Total records: {len(df):,}")
    print(f"    - Normal sessions (label=0): {sum(df['activity_label'] == 0):,} ({(df['activity_label'] == 0).mean():.1%})")
    print(f"    - Suspicious sessions (label=1): {sum(df['activity_label'] == 1):,} ({(df['activity_label'] == 1).mean():.1%})")
    print(f"    - Distinct employee IDs: {df['employee_id'].nunique()}")
    print("\nFeature Summary:")
    print(df.describe().T[["count", "mean", "std", "min", "max"]])

if __name__ == "__main__":
    main()

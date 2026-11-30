# Smart Session Guardian: Synthetic Telemetry Dataset Documentation

## 1. Overview & Purpose
The `session_dataset.csv` synthetic dataset was engineered to support the training, validation, and benchmarking of adaptive Zero-Trust machine learning models (specifically **Isolation Forest** for unsupervised anomaly detection and **Random Forest** for supervised classification).

The dataset mirrors real-world cloud enterprise session activity across **100 enterprise employees** (`EMP-1001` through `EMP-1100`) across 6,000 distinct session observations.

- **Storage Location**: `data/session_dataset.csv`
- **Total Records**: 6,000 observations
- **Features**: 11 predictor features + 1 target activity label
- **Target Distribution**: ~82% Normal Session Activity, ~18% Suspicious / Adversarial Sessions
- **Reproducibility**: Fixed random seed (`seed = 42`) using NumPy and Python `random` libraries.

---

## 2. Feature Schema & Definitions

| # | Feature Column | Data Type | Permitted Domain | Description & Behavioral Meaning |
|---|----------------|-----------|------------------|-----------------------------------|
| 1 | `employee_id` | String / Categorical | `EMP-1001` - `EMP-1100` | Unique employee identifier, used for anti-leakage grouping. |
| 2 | `login_hour` | Integer | `0` - `23` | Hour of day when the session was initialized. |
| 3 | `ip_address_change` | Binary Flag | `0` or `1` | `1` indicates client IP address changed mid-session. |
| 4 | `device_change` | Binary Flag | `0` or `1` | `1` indicates device fingerprint changed during an active session (cookie hijacking indicator). |
| 5 | `new_device_status` | Binary Flag | `0` or `1` | `1` indicates login was established from an unregistered/untrusted device. |
| 6 | `session_duration` | Float | `1.0` - `240.0` mins | Total active session lifespan in minutes. |
| 7 | `failed_login_attempts` | Integer | `0` - `9` | Number of failed password attempts preceding the session. |
| 8 | `number_of_requests` | Integer | `5` - `950` | Total HTTP requests dispatched during the session. |
| 9 | `resource_access_frequency` | Float | `0.1` - `45.0` req/min | Request velocity (`number_of_requests / session_duration`). |
| 10 | `sensitive_resource_access` | Ordinal Integer | `0`, `1`, `2`, `3` | `0`: Public, `1`: Internal Low, `2`: Confidential/Medium, `3`: Critical/Production. |
| 11 | `behaviour_deviation` | Float | `0.0000` - `1.0000` | Continuous entropy score measuring behavioral deviation from baseline employee norms. |
| 12 | `activity_label` | Binary Target | `0` or `1` | Ground truth label: `0 = Normal`, `1 = Suspicious`. |

---

## 3. Behavioral Modeling & Distribution Methodology

### A. Normal Enterprise Baseline (`activity_label = 0`)
Normal employee sessions were generated under realistic enterprise working constraints:
- **Login Hours**: Centered in typical business hours (08:00 – 18:00), modeled via a clipped Gaussian distribution ($\mu=13.0, \sigma=2.8$).
- **Network / Device Stability**: Extremely low rates of mid-session IP mutation ($p < 0.04$) and device mutation ($p < 0.01$).
- **Authentication**: High success rate ($p > 0.92$ zero failed attempts; rarely 1-2 minor typos).
- **Request Pacing**: Steady, human interaction speeds ($0.5$ to $3.5$ requests per minute).
- **Resource Sensitivity**: Skewed toward unclassified and low-sensitivity endpoints ($p_{0} = 0.65, p_{1} = 0.25, p_{2} = 0.08, p_{3} = 0.02$).
- **Behavioral Deviation**: Low Beta distribution ($\alpha=1.5, \beta=9.0$), yielding scores primarily between $0.02$ and $0.25$.

### B. Adversarial Archetypes (`activity_label = 1`)
Suspicious sessions were modeled across four prevalent cloud threat attack vectors:
1. **Session Hijacking & Cookie Theft**: Mid-session device mutation (`device_change = 1`), IP change (`ip_address_change = 1`), off-hours activity, elevated deviation ($\ge 0.68$), and targeting sensitive resources (levels 2 and 3).
2. **Credential Stuffing & Brute Force**: Repeated failed authentication attempts ($3$ to $9$), short session duration ($< 8$ min), automated request bursts.
3. **Insider Threat & Rapid Data Exfiltration**: Disproportionate request volume ($350$ to $950$ requests), very high frequency ($> 15$ req/min), focusing exclusively on Level 3 (Critical) confidential endpoints.
4. **Off-Hours Reconnaissance Probes**: Activity initiated between 01:00 AM and 05:00 AM, unfamiliar IP and device fingerprints, scanning endpoints.

---

## 4. Anti-Data-Leakage Design
To prevent synthetic session leakage between training and testing sets:
- The dataset preserves explicit `employee_id` identifiers.
- Preprocessing and train/test splitting partitions the dataset by **Employee Grouping** (e.g., 80 employees in training, 20 employees strictly reserved for out-of-sample testing).
- `StandardScaler` transformations are fitted exclusively on the training partition and subsequently applied to the test partition and real-time inference detector.

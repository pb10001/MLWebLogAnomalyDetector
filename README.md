# ML Web Log Anomaly Detector

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/ML-Isolation%20Forest-F7931E?logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

An unsupervised Machine Learning security tool that parses raw Nginx/Apache **Combined Log Format (CLF)** access logs, extracts lexical, endpoint, and behavioral features, and flags web attacks (**SQL Injection**, **XSS**, **Path Traversal**, **Command Injection**, **Reconnaissance**, and **Brute-Force**) without requiring labeled training data.

---

## Why Unsupervised Two-Layer Detection?

Traditional Web Application Firewalls (WAFs) rely on static signatures that break on obfuscated or novel payloads, while naive single-layer Isolation Forest models suffer from two well-known pitfalls on HTTP traffic:

1. **Left-tail false positives:** Standard symmetric models flag short benign routes (like `GET /`) as outliers just for having minimal length or zero entropy.
2. **Duplicate-row masking:** Repeated brute-force requests (`POST /login 401` × 30) collapse onto the same point in feature space, forming a dense cluster that hides from single-row tree isolation.

This engine solves both using a **Two-Layer Isolation Forest**:

```text
Raw access.log (CLF)
        │
        ▼
  Regex Log Parser  ──►  Pandas DataFrame + Parse Stats
        │
        ▼
 Feature Engineering (lexical + endpoint rarity + IP behavior)
        │
        ├──► Layer 1: Request-Level Isolation Forest
        │      (catches single-request SQLi, XSS, Traversal, Recon)
        │
        └──► Layer 2: IP-Level Behavioral Isolation Forest
               (1 row per IP — immune to masking, catches Brute-Force & Scanners)
        │
        ▼
 Combined Score = max(request_score, ip_score)
        │
        ▼
 Severity Tagging + Human-Readable Reasons ──► CLI & Streamlit SOC Dashboard
```

---

## Feature Engineering

| Feature | Layer | Purpose |
| :--- | :---: | :--- |
| `url_length_excess` | Request | Positive excess above median URL length (prevents penalizing short routes like `/`). |
| `url_entropy_excess` | Request | Positive excess above median Shannon entropy (flags obfuscated/encoded payloads). |
| `special_chars` | Request | Count of injection-relevant characters (`' ; " < > % \|`). |
| `encoded_chars` | Request | Count of URL-encoded byte sequences (`%XX`). |
| `has_traversal` | Request | Presence of traversal or hidden-file indicators (`..`, `/.env`, `/.git`). |
| `error_path_rarity` | Request | `is_error_status / unique_ips_for_endpoint` — separates widespread benign 404s (`/favicon.ico`) from single-IP recon probes (`/.env`, `/wp-login.php`). |
| `ip_error_rate` | IP | Fraction of `4xx`/`5xx` responses per source IP (keeps benign high-volume monitors like `kube-probe` clean). |
| `ip_error_count_log` | IP | `log1p` of total error responses per IP. |
| `ip_post_ratio` | IP | Fraction of `POST` requests per IP (highlights credential brute-force). |
| `ip_avg_special` | IP | Mean special-character density across an IP's requests. |
| `ip_max_entropy_excess` | IP | Peak excess URL entropy observed from an IP. |
| `ip_error_burst_rate` | IP | Errors per active minute for each IP. |

---

## Benchmark (Synthetic Realistic Traffic)

Evaluated across **20 randomized 1,000-line logs** mixing normal browsing sessions (Markov page transitions, static asset caching `304`, `/favicon.ico` 404s, benign `Googlebot` crawls, and `kube-probe` healthchecks) with 5% attack bursts (`sqli`, `bruteforce`, `scanner`, `probe`, `stealth`):

| Metric | Single-Layer Baseline | Two-Layer Detector |
| :--- | :---: | :---: |
| **Precision** | 0.756 | **1.000** |
| **Recall** | 0.718 | **1.000** |
| **F1-Score** | 0.736 | **1.000** |
| **ROC-AUC** | — | **1.0000** |
| **Brute-Force Recall** | 29.7% | **100.0%** |
| **Benign Bot / Healthcheck FP** | 0.3% | **0.0%** |

---

## Quickstart

```bash
git clone https://github.com/pb10001/MLWebLogAnomalyDetector.git
cd MLWebLogAnomalyDetector
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### CLI Usage (`main.py`)

```bash
# Generate a synthetic access log (+ ground-truth CSV for evaluation)
python3 main.py generate -n 1000 -r 0.05 --seed 42

# Analyze a log file in the terminal (optional CSV/JSON alert export)
python3 main.py detect data/sample_access.log --top 15 --export data/alerts.csv

# Use automatic score cutoff instead of manual contamination rate
python3 main.py detect data/sample_access.log --auto --threshold 0.70

# Evaluate precision, recall, F1, and ROC-AUC against ground-truth labels
python3 main.py eval data/sample_access.log --labels data/sample_access.labels.csv

# Launch the interactive Streamlit SOC dashboard
python3 main.py ui --port 8501
```

---

## Interactive Dashboard

Launch with `python3 main.py ui` (or `streamlit run src/dashboard.py`):

![Overview Tab](assets/Main_dashboard.png)
*__Overview:__ Top-level KPIs, sidebar sensitivity and synthetic log controls, anomaly score distribution with the decision threshold line, traffic/anomaly timeline, and the interactive two-layer scatter plot (`Request Score` vs. `IP Score`).*

![Alert Triage Tab](assets/Dash1.png)
*__Alert Triage:__ Filterable table of flagged requests by severity (`Critical`, `High`, `Medium`), detection layer, HTTP method, or search query, with per-layer scores, human-readable signal reasons, and one-click CSV/JSON export.*

![Threat Actors Tab](assets/Dash2.png)
*__Threat Actors (IPs):__ Ranked suspicious source IP summary (severity, error rate, POST ratio, active window, top signals) paired with the chronological IP Activity Inspector to audit an attacker's full request history.*

![Model Diagnostics Tab](assets/Dash3.png)
*__Model Diagnostics:__ HTTP status code breakdown, Normal vs. Anomaly feature averages, and ground-truth evaluation metrics (Precision, Recall, F1-Score, ROC-AUC) when running on synthetic datasets.*

---

## Project Structure

```text
MLWebLogAnomalyDetector/
├── main.py                  # Unified CLI entry point (generate, detect, eval, ui)
├── src/
│   ├── __init__.py
│   ├── generator.py         # Session-based synthetic Nginx/Apache CLF log generator
│   ├── detector.py          # Parser, feature engineering, two-layer Isolation Forest
│   └── dashboard.py         # Streamlit SOC triage dashboard
├── tests/
│   └── test_detector.py     # Unit and end-to-end pipeline tests
├── data/                    # Generated logs and exports (gitignored)
├── assets/                  # Screenshots and documentation media
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

---

## License

This project is licensed under the [MIT License](LICENSE).

# PayGuard Risk Center — Mobile Money Fraud Detection

**PayGuard Risk Center** is a standalone digital banking security portal and REST API for real-time mobile money fraud screening, batch CSV ledger auditing, and analyst alert review. Built with **Python FastAPI**, **Jinja2**, **Tailwind CSS**, **SQLite**, and a **scikit-learn Random Forest** model trained on the **PaySim** mobile money dataset.

---

## Interface Preview

![PayGuard Risk Center Dashboard](assets/payguard-dashboard.png)

*PayGuard Risk Center showing the Transaction Screening form, interactive AI Risk Score Threshold slider (`10%–90%`, default `30%`), `USD ($)` / `LKR (Rs)` currency switcher, instant **APPROVED / BLOCKED** security receipt, and live fraud analytics.*

---

## Project Overview & Real-World Purpose

Mobile money networks process millions of transfers where fraudulent activity—typically unauthorized account takeovers that drain a victim's balance via `TRANSFER` and `CASH_OUT` rails—is extremely rare (**0.12%** of transactions) yet financially devastating.

### Why 99.97% Accuracy Alone Is Not Enough
On a heavily imbalanced dataset where **99.88%** of transactions are legitimate, a naive model that simply approves every single transaction achieves **99.88% accuracy** while catching **0% of fraud**.

In our project's held-out evaluation, the trained Random Forest achieved **99.97% overall accuracy** and **92.3% precision** (only **1** false alarm across 19,983 legitimate transactions), but **70.6% recall** at scikit-learn's default `50%` probability cutoff—meaning **~29.4% of fraudulent transactions (5 out of 17)** slipped through undetected.

PayGuard Risk Center is designed specifically to bridge that gap for real-world fraud operations:
1. **Recall-Focused Default Cutoff (30%):** Instead of waiting until a transaction reaches `50%` probability, PayGuard classifies any payment scoring **30% (`0.30`) or higher** as **BLOCKED (Fraudulent)** by default to capture borderline account drains before funds leave the network.
2. **Adjustable AI Risk Score Threshold Slider (`10% – 90%`):** Fraud teams can tune sensitivity on the fly—lowering the cutoff during high-attack windows to maximize **Recall** (money saved) or raising it to maximize **Precision** (fewer customer declines).
3. **Explainable Risk Factors & Human-in-the-Loop Triage:** Every decision receipt explains *why* a payment was approved or blocked in plain English (e.g., full origin account drain, unchanged zero destination balance, high-value watch rule), and every alert is logged to SQLite (`fraud_audit.db`) so analysts can confirm fraud or dismiss false positives.

---

## Architecture

```mermaid
flowchart LR
    User["Fraud Analyst / Banking Portal\n(Jinja2 + Tailwind CSS)"]
    API["FastAPI Backend\n(main.py)"]
    Enc["LabelEncoder\n(encoder.joblib)"]
    Model["RandomForestClassifier\n(fraud_model.joblib)"]
    DB[("SQLite Audit Store\n(fraud_audit.db)")]
    CSV["Flagged Fraud Report\n(.csv Export)"]

    User -->|"Single Screen / Batch CSV / Triage"| API
    API -->|"Validate (HTTP 422) & encode channel"| Enc
    Enc -->|"7-feature vector"| Model
    Model -->|"Fraud probability >= threshold"| API
    API -->|"Log checks & flagged alerts"| DB
    DB -->|"Review Queue & Live Analytics"| User
    API -->|"Export flagged transactions"| CSV
```

---

## Dataset & Model Details

All metrics and specifications below are verified directly against `fraud_model.joblib`, `encoder.joblib`, `big_data_final_project (1).ipynb`, and the project documentation in this repository.

### PaySim Dataset Summary
- **Total Records:** `1,344,126` mobile money transactions across `11` raw attributes (`step`, `type`, `amount`, `nameOrig`, `oldbalanceOrg`, `newbalanceOrig`, `nameDest`, `oldbalanceDest`, `newbalanceDest`, `isFraud`, `isFlaggedFraud`).
- **Class Distribution (Severe Imbalance):**
  - **Legitimate (`isFraud = 0`):** `1,342,557` (`99.88%`)
  - **Fraudulent (`isFraud = 1`):** `1,568` (**`0.1167%`**, approx. **`0.12%`** fraud prevalence; 1 unlabeled row dropped before training)
- **Transaction Type Breakdown (5 Channels):**

| Payment Channel (`type`) | Label Encoding (`encoder.joblib`) | Transaction Count | Share of Dataset |
| :--- | :---: | :---: | :---: |
| `CASH_OUT` (Cash Withdrawal) | `1` | `479,577` | `35.68%` |
| `PAYMENT` (Merchant Payment) | `3` | `450,012` | `33.48%` |
| `CASH_IN` (Cash Deposit) | `0` | `294,000` | `21.87%` |
| `TRANSFER` (Account Transfer) | `4` | `111,565` | `8.30%` |
| `DEBIT` (Direct Debit) | `2` | `8,972` | `0.67%` |

- **High-Value Threshold Finding (`$200,000` / `Rs 60,000,000`):**
  Exploratory analysis engineered a `HighAmount` indicator at `200,000` and found that fraud incidence rises **4.44×** above this threshold:
  - Below `200,000`: `578` fraud cases out of `970,228` transactions (**`0.0596%`** fraud rate)
  - `200,000` or above: `990` fraud cases out of `373,897` transactions (**`0.2648%`** fraud rate)

### Model Configuration & Feature Importances
- **Model Artifact:** `fraud_model.joblib` (`1.86 MB`, `1,955,034` bytes) + `encoder.joblib` (`523` bytes)
- **Estimator:** `sklearn.ensemble.RandomForestClassifier`
- **Hyperparameters:** `n_estimators=100` (100 decision trees), `criterion="gini"`, `max_features="sqrt"`, `max_depth=None`, `min_samples_split=2`, `min_samples_leaf=1`, `bootstrap=True`, `random_state=42`, `n_jobs=-1`
- **7 Input Features & Measured Feature Importances (from `fraud_model.joblib`):**

| Rank | Feature Name | Banking Portal Label | Model Weight |
| :---: | :--- | :--- | :---: |
| 1 | `newbalanceDest` | Recipient New Balance | **26.69%** |
| 2 | `oldbalanceOrg` | Sender Starting Balance | **21.86%** |
| 3 | `amount` | Transaction Amount | **19.25%** |
| 4 | `step` | Transaction Hour | **17.41%** |
| 5 | `oldbalanceDest` | Recipient Starting Balance | **9.28%** |
| 6 | `type_encoded` | Payment Channel (encoded `type`) | **3.29%** |
| 7 | `newbalanceOrig` | Sender Remaining Balance | **2.22%** |

### Model Evaluation Metrics (Held-Out Test Evaluation)
Evaluated with an 80/20 train/test split (`random_state=42`) on the sampled 100,000-transaction evaluation set (`80,000` train / `20,000` test) at the standard `50%` decision boundary:

| Metric | Value | Interpretation |
| :--- | :---: | :--- |
| **Overall Accuracy** | **99.97%** | `19,994` of `20,000` test transactions classified correctly |
| **Fraud Precision** | **92.3%** (`12 / 13`) | Very low false-positive rate (`1` false alarm per `20,000` legitimate transactions) |
| **Fraud Recall** | **70.6%** (`12 / 17`) | Caught `12` fraud cases and missed `5` at a 50% cutoff — motivating PayGuard's default **30%** cutoff |
| **Fraud F1-Score** | **79.9%** | Harmonic balance of fraud precision and recall |
| **Confusion Matrix** | `TN=19,982`, `FP=1`, `TP=12`, `FN=5` | Strong class separation with minimal customer friction |

---

## Current PayGuard Risk Center Features

1. **Transaction Screening & Instant Security Receipt**
   - Clean banking form for all 7 transaction attributes with plain-English helper descriptions for **Starting Balance**, **Remaining Balance**, **New Balance**, **Payment Channel**, **Transaction Amount**, and **Transaction Hour**.
   - Subtle one-click example links: **Try Sample: Safe Merchant Payment** and **Try Sample: Suspicious Account Drain**.
   - Generates a realistic **Transaction Security Receipt** displaying a Reference ID (`REF #TXN-00001`), **APPROVED** or **BLOCKED** stamp, **Risk Score %** gauge with an active cutoff pin, plain-English bulleted decision drivers, and balance movement breakdown.

2. **Interactive AI Risk Score Threshold Slider (`10% – 90%`, Default `30%`)**
   - Adjusts the live blocking cutoff across both Single Transaction Screening and Batch CSV Upload & Audit (persisted in `localStorage`, with a one-click **Reset 30%** button).
   - Built-in **How thresholds work** tooltip clearly explaining the difference between the **AI Risk Score Threshold slider (`10%–90%`)** and the fixed **`$200,000` / `Rs 60,000,000` High-Value Business Threshold** compliance watch rule.

3. **Currency Switcher (`USD ($)` / `LKR (Rs)`)**
   - Header toggle switching all receipts, balances, KPI totals (**Total Money Saved**, **Total Blocked Amount**), risk signals, and the high-value threshold between **US Dollars (`$`)** and **Sri Lankan Rupees (`Rs`)** using a clean **`1 USD = Rs 300`** display rate (`$200,000` = `Rs 60,000,000`) with thousand separators.

4. **Live Fraud Analytics Overview**
   - **Fraud Distribution by Payment Channel:** Visualizes risk share across `TRANSFER`, `CASH_OUT`, and `PAYMENT` (updates live from `fraud_audit.db` as alerts accumulate, or shows the PaySim benchmark profile on a fresh database).
   - **Top Risk Engine Decision Drivers:** Displays the live ranked feature weights directly from `fraud_model.joblib`.

5. **Batch CSV Upload & Audit**
   - Drag-and-drop uploader for any PaySim-formatted `.csv` file (up to **100,000 rows** per upload).
   - Handles missing, blank, or `NaN` numeric cells gracefully without crashing while rejecting negative amounts/balances, oversized files, and invalid transaction types with HTTP `422` messages.
   - Displays **4 KPI Summary Cards** (**Total Transactions Scanned**, **Fraudulent Transactions Flagged**, **Fraud Rate (%)**, and **Total Money Saved**), a **Download Sample CSV** shortcut, and a **Download Fraud Report (.csv)** export containing all flagged rows.

6. **SQLite Audit History & Analyst Review Queue (`fraud_audit.db`)**
   - Automatically logs every single transaction check and every batch-flagged fraud row with timestamp, transaction details, `fraud_probability`, `risk_reasons`, and review `status` (`Pending Review`, `Confirmed Fraud`, or `False Positive`).
   - Tracks **Total Blocked Amount** across sessions, supports status filtering, provides per-row **Confirm Fraud** and **Dismiss (False Positive)** triage buttons, and includes a **Clear Audit Log** button.

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | PayGuard Risk Center dashboard (`?tab=single\|batch\|audit`) |
| `POST` | `/predict` | Single-transaction screening form (`422` on invalid/negative input) |
| `POST` | `/batch/audit` | Batch CSV upload & audit (`max 100,000 rows`, `422` on validation errors) |
| `GET` | `/batch/report/{report_id}` | Export flagged fraudulent transactions as a `.csv` report |
| `GET` | `/batch/sample` | Download a 10-row sample PaySim `.csv` file for testing |
| `POST` | `/audit/{record_id}/status` | Mark a saved alert as `Confirmed Fraud` or `False Positive` |
| `POST` | `/audit/clear` | Clear all saved records from `fraud_audit.db` |
| `POST` | `/api/predict` | JSON API for single-transaction scoring (accepts optional `threshold`) |
| `POST` | `/api/batch/audit` | JSON API for batch CSV auditing (accepts optional `threshold`) |
| `GET` | `/api/audit` | JSON API returning saved audit queue records and cross-session totals |
| `PATCH` | `/api/audit/{record_id}` | JSON API to update an alert's review status |
| `DELETE` | `/api/audit` | JSON API to clear saved audit records |
| `GET` | `/health` | Readiness check verifying `fraud_model.joblib` and `encoder.joblib` (`200` / `503`) |

---

## Folder Structure

```text
fraud-application/
├── main.py                  # FastAPI backend, ML inference (30% default cutoff), batch CSV engine, SQLite audit store
├── templates/
│   └── index.html           # PayGuard Risk Center UI (Tailwind CSS, 3 tabs, USD/LKR switcher, threshold slider)
├── assets/
│   └── payguard-dashboard.png # Dashboard screenshot displayed in README Interface Preview
├── fraud_model.joblib       # Trained RandomForestClassifier (100 trees, 1.86 MB)
├── encoder.joblib           # Fitted LabelEncoder for 5 PaySim transaction channels (523 B)
├── test_app.py              # Automated pytest suite (26 tests covering inference, 422 validation, CSV, SQLite, thresholds)
├── requirements.txt         # Runtime and test Python dependencies
├── .gitignore               # Ignores caches, virtualenvs, fraud_audit.db, temp files, and large CSV datasets
└── README.md                # Project documentation
```

*(Local runtime file `fraud_audit.db` is created automatically on startup and excluded from Git via `.gitignore`.)*

---

## Setup, Run & Test Instructions

### 1. Install Dependencies
```powershell
py -3.11 -m pip install -r requirements.txt
```
*(Or `pip install -r requirements.txt` if Python 3.11+ is your default `python` / `pip`.)*

### 2. Start the Web Application
```powershell
py -3.11 -m uvicorn main:app --reload
```
- **Web Dashboard:** http://127.0.0.1:8000
- **Health Check:** http://127.0.0.1:8000/health
- **Interactive API Docs (Swagger):** http://127.0.0.1:8000/docs

### 3. Run the Automated Test Suite
```powershell
py -3.11 -m pytest -v
```
Expected result: **26 passed** covering single & batch scoring, strict HTTP `422` validation, the `100,000`-row CSV cap, graceful `NaN` cell handling, `30%` default & custom threshold cutoffs, SQLite persistence, and `/health` readiness checks.

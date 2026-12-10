# 🛡️ DriftGuard AI

**Autonomous Concept Drift Detection & Self-Healing MLOps Platform**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi&logoColor=white)](https://driftguard-api-3j4s.onrender.com/docs)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)](https://driftguard-ai-9xt6.onrender.com/)
[![MLflow](https://img.shields.io/badge/MLflow-Lifecycle%20Tracking-0194E2?logo=mlflow&logoColor=white)](https://mlflow.org/)
[![Render](https://img.shields.io/badge/Cloud-Render-46E3B7?logo=render&logoColor=black)](https://render.com/)
---

## 📖 Introduction

Machine learning models rarely fail with a loud software crash—instead, they degrade silently when real-world data patterns shift away from the data they were trained on (**concept drift**). Left unmonitored, a model that achieved 95% accuracy during training can quietly make costly predictions in production for weeks.

**DriftGuard AI** solves this problem with a closed-loop, self-healing MLOps workflow. It continuously watches model prediction errors in real time using **Adaptive Windowing (`ADWIN`)**, pinpoints statistically significant drift the moment it happens, and coordinates automated model retraining and version promotion (`v1.0 → v2.0 → v3.0...`)—all without exposing private customer data or proprietary model weights.

---

## 🌐 Live Deployment

| Service | Live URL | Interface | Who It Is For & What It Does |
| :--- | :--- | :--- | :--- |
| **Interactive Web App** | https://driftguard-ai-9xt6.onrender.com/ | Streamlit UI | **For Humans:** 1-click drift demo, custom `.pkl`/`.csv` upload & auto-renewal, industrial case study, and copy-paste integration snippets. |
| **API Playground** | https://driftguard-api-3j4s.onrender.com/docs | Swagger UI | **For Evaluators & Developers:** Interactive browser dashboard to test backend endpoints without writing client code. |
| **Production REST API** | `https://driftguard-api-3j4s.onrender.com` | FastAPI Backend | **For ML Pipelines:** Headless HTTP server receiving `/register`, `/monitor`, and `/renew` requests 24/7. |

> **Free-Tier Cold Start Notice:** Both cloud services run on Render's free tier and automatically sleep after 15 minutes of inactivity. If a service is asleep, your first request takes **~40–50 seconds** to wake the container; every subsequent action runs immediately.

---

## ✨ Key Features

* **Privacy-Preserving Production Monitoring:** External ML services compute scalar prediction errors locally (`abs(actual - predicted)`) and transmit only those numeric error scores—raw customer features and `.pkl` model weights never leave your server.
* **Parameter-Free Statistical Drift Detection:** Uses `river`'s **ADWIN** (Adaptive Windowing) algorithm to automatically detect distribution shifts in streaming error rates without brittle, hand-tuned thresholds.
* **Infinite Closed-Loop Renewal (`v1 → v2 → v3...`):**
  * In the **Web Sandbox**, DriftGuard clones the uploaded scikit-learn estimator, retrains it on the shifted window, visualizes error recovery, and exports a downloadable replacement `.pkl` model.
  * In the **REST API**, DriftGuard signals `"drift_detected": true` so your pipeline retrains locally and calls `/renew` to reset the baseline for the new version.
* **Experiment & Version Auditing:** Logs baseline statistics, drift events, and post-renewal evaluation metrics (`MAE`, `R²`, etc.) to **MLflow**.

---

## 🏗️ System Architecture

DriftGuard AI decouples visual experimentation from automated production monitoring across two independent microservices:

1. **Visual Sandbox Service (`app.py` — Streamlit):**
   * Standalone interactive application for human users.
   * Splits uploaded sequential datasets into an initial **25% healthy baseline** and streams the remaining **75%** row-by-row through ADWIN.
   * Automatically clones and retrains the model upon drift detection and generates interactive Plotly diagnostics.
2. **Production Monitoring Engine (`api.py` — FastAPI + River + MLflow):**
   * Stateful backend service managing isolated `ADWIN` detectors per `project_id`.
   * Exposes REST endpoints (`/register`, `/monitor`, `/renew`, `/projects`, `/health`) backed by an SQLite **MLflow** tracking store.

---

## 🚀 Complete Usage Guide

### 1. Using the Interactive Web App (No Coding Required)

Visit **[https://driftguard-ai-9xt6.onrender.com/](https://driftguard-ai-9xt6.onrender.com/)**:

* **Tab 1 — `🚀 Upload & Auto-Heal Sandbox`:**
  * **1-Click Demo Mode:** Leave *"⚡ Use built-in sample model & dataset automatically"* checked and click **▶️ Run Live Drift Monitor & Auto-Renewal**. DriftGuard streams a pre-trained model row-by-row, catches the exact drift point, trains a fresh `v2` model, plots pre- vs. post-renewal error reduction, and provides a **⬇️ Download Renewed Replacement Model** button.
  * **Custom Model Mode:** Uncheck the sample box, upload your own scikit-learn estimator (`.pkl` or `.joblib`) and evaluation `.csv` file, select the target column from the dropdown, and click Run to generate a renewed `.pkl` artifact.
* **Tab 2 — `🏭 Industrial Case Study`:**
  * Explore unsupervised drift detection on real industrial railway sensor telemetry (MetroPT-3) using `IsolationForest` + `ADWIN`.
* **Tab 3 — `🔌 REST API & Architecture`:**
  * Copy ready-to-use Python integration code pre-configured with your live FastAPI endpoint URL.

---

### 2. Connecting Any Python ML Pipeline (REST API)

Add the three lifecycle calls below into your existing training, inference, and retraining scripts. Your model and dataset stay completely private on your own infrastructure:

```python
import requests

DRIFTGUARD_URL = "[https://driftguard-api-3j4s.onrender.com](https://driftguard-api-3j4s.onrender.com)"

# 1. Run ONCE after training v1.0 to register normal validation errors
requests.post(f"{DRIFTGUARD_URL}/register", json={
    "project_id": "fraud-detector-prod",
    "model_version": "v1.0",
    "baseline_scores": [0.02, 0.03, 0.02, 0.04, 0.03, 0.02, 0.03, 0.04, 0.02, 0.03],
    "adwin_delta": 0.01
})

# 2. Run continuously in production with scalar errors: abs(actual - predicted)
resp = requests.post(f"{DRIFTGUARD_URL}/monitor", json={
    "project_id": "fraud-detector-prod",
    "scores": [0.85, 0.91, 0.88, 0.89, 0.92, 0.87, 0.90, 0.93, 0.86, 0.91]
}).json()

# 3. Automatically retrain locally and promote v2.0 when drift is detected
if resp.get("drift_detected"):
    print("Concept drift detected! Retraining model on recent data...")
    # new_model.fit(X_recent, y_recent)
    requests.post(f"{DRIFTGUARD_URL}/renew", json={
        "project_id": "fraud-detector-prod",
        "new_model_version": "v2.0",
        "new_baseline_scores": [0.02, 0.02, 0.03, 0.02, 0.02, 0.03, 0.02, 0.02, 0.03, 0.02],
        "metrics": {"mae": 0.022, "r2": 0.96}
    })
```

---

### 3. Testing the Backend in Your Browser (Swagger UI)

To test the FastAPI backend manually without writing any Python code, open **[https://driftguard-api-3j4s.onrender.com/docs](https://driftguard-api-3j4s.onrender.com/docs)**:

1. **Register a Project (`POST /register`):**
   * Click **Try it out**, set `"project_id": "demo"` with 10 low baseline scores (`[0.02, 0.03, ...]`), and click **Execute**.
2. **Simulate Model Degradation (`POST /monitor`):**
   * Click **Try it out**, set `"project_id": "demo"` with 25 elevated error scores (`[0.85, 0.91, 0.88, ...]`), and click **Execute**.
   * The server responds with `"status": "DRIFT_DETECTED"` and `"drift_detected": true`.
3. **Promote a Renewed Model (`POST /renew`):**
   * Click **Try it out**, set `"project_id": "demo"`, `"new_model_version": "v2.0"`, and 10 fresh low baseline scores, then click **Execute** to reset status to `"HEALTHY"`.
4. **Inspect Active State (`GET /projects`):**
   * Click **Try it out** → **Execute** to confirm `"active_model_version": "v2.0"` and `"total_drift_events": 1`.

> **ADWIN Windowing Tip:** River's `ADWIN` checks for distribution changes every `clock=32` points (with `min_window_length=5`). When testing `/docs` manually, make sure cumulative registered + monitored points reach at least 32 observations so ADWIN executes a window check.

---

## 📡 REST API Reference

| Method | Endpoint | Required Fields | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/health` | — | Verifies that the FastAPI server is awake and healthy. |
| `POST` | `/register` | `project_id`, `model_version`, `baseline_scores` | Creates an ADWIN detector and logs baseline metrics to MLflow. |
| `POST` | `/monitor` | `project_id`, `scores` | Evaluates incoming error scores and returns `drift_detected` (`true`/`false`). |
| `POST` | `/renew` | `project_id`, `new_model_version`, `new_baseline_scores` | Resets ADWIN for the updated model version and records metrics. |
| `GET` | `/projects` | — | Returns all registered projects, active versions, statuses, and drift counts. |

---

## 📁 Repository Structure

```text
driftguard-ai/
├── app.py               # Streamlit frontend (sandbox, case study, API guide)
├── api.py               # FastAPI backend (ADWIN detectors + MLflow tracking)
├── requirements.txt     # Python dependencies
└── README.md            # Project documentation
```

---

## 💻 Local Installation & Setup

```bash
# 1. Clone the repository
git clone [https://github.com/aishwari26/driftguard-ai.git](https://github.com/aishwari26/driftguard-ai.git)
cd driftguard-ai

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the FastAPI backend (Terminal 1)
uvicorn api:app --host 0.0.0.0 --port 8000 --reload

# 5. Run the Streamlit web app (Terminal 2)
streamlit run app.py
```

---

## 🛠️ Tech Stack

* **Drift Detection:** `river` (`ADWIN`)
* **Machine Learning & Data Processing:** `scikit-learn`, `pandas`, `numpy`, `joblib`
* **Backend API & Experiment Tracking:** `FastAPI`, `Uvicorn`, `Pydantic`, `MLflow` (SQLite backend)
* **Frontend & Visualization:** `Streamlit`, `Plotly`
* **Cloud Hosting:** `Render`

---
---

## 👩‍💻 Author

**Aishwari Bambale**  
* GitHub: [@aishwari26](https://github.com/aishwari26)

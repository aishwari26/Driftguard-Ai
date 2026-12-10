# 🛡️ DriftGuard AI

**Autonomous Concept Drift Detection & Self-Healing MLOps Platform**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20UI-FF4B4B?logo=streamlit&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-Experiment%20Tracking-0194E2?logo=mlflow&logoColor=white)
![Render](https://img.shields.io/badge/Cloud-Render-46E3B7?logo=render&logoColor=black)

DriftGuard AI is an end-to-end MLOps platform that continuously monitors machine learning models for **concept drift** using Adaptive Windowing (**ADWIN**) and coordinates closed-loop **Continuous Training (`v1.0 → v2.0 → v3.0...`)** when real-world data distributions shift.

---

## 🌐 Live Deployment

| Service | URL | Interface Type | Purpose |
| :--- | :--- | :--- | :--- |
| **Interactive Web App** | https://driftguard-ai-9xt6.onrender.com/ | Streamlit UI | Visual drift sandbox, custom `.pkl`/`.csv` upload & auto-renewal, case study, and code snippets. |
| **API Playground** | https://driftguard-api-3j4s.onrender.com/docs | Swagger UI | Browser-based control panel to test backend endpoints without writing client code. |
| **REST API Base URL** | `https://driftguard-api-3j4s.onrender.com` | FastAPI Backend | Headless HTTP service receiving `/register`, `/monitor`, and `/renew` requests from ML pipelines. |

> **Note on Cold Starts:** Both services run on Render's free tier and spin down after 15 minutes of inactivity. The initial request after an idle period takes **~40–50 seconds** to wake the container, after which subsequent requests execute immediately.

---

## 🏗️ System Architecture

DriftGuard AI separates interactive visual analysis from automated production monitoring across two independent microservices:

```text
┌──────────────────────────────────────────────────────────────────────┐
│  1. VISUAL SANDBOX (Streamlit — app.py)                              │
│     • Upload .pkl/.joblib model + .csv stream (or use built-in demo) │
│     • Baseline split (25%) ──► ADWIN Stream (75%) ──► Auto-Retrain   │
│     • Exports downloadable renewed model artifact (v2.pkl)           │
└──────────────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────────────┐
│  2. PRODUCTION MONITORING ENGINE (FastAPI — api.py)                  │
│                                                                      │
│   Client ML Pipeline (Private Data & Weights Stay Local)             │
│     ├── POST /register  ──► Initializes per-project ADWIN detector   │
│     ├── POST /monitor   ──► Evaluates scalar error scores            │
│     │                       └── Returns {"drift_detected": true}     │
│     └── POST /renew     ──► Resets ADWIN baseline for v2.0+          │
│                                                                      │
│   Persistence Layer: SQLite-backed MLflow Tracking Store             │
└──────────────────────────────────────────────────────────────────────┘

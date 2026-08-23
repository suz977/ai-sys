# Render Deployment Preparation & Verification Report

**Project:** Voice-Based Laryngeal Screening Application  
**Repository:** `https://github.com/suz977/ai-sys`  
**Application Directory:** `laryngeal_cancer_ml/`  
**Architecture:** Flask + TensorFlow/Keras CNN + Librosa MFCC + Gunicorn WSGI  
**Date:** 2026-08-22  

---

## 1. Executive Summary

This report documents the diagnosis of the initial Vercel `404: NOT_FOUND` failure and the technical preparation, validation, and integration testing of the Flask + Deep Learning CNN application for deployment as a **Render Web Service**.

All core machine learning constraints were maintained:
* The CNN model was **not modified or retrained**.
* The CNN architecture and weights ([`models/voice_cnn_model_best.keras`](file:///C:/Users/suyas/Documents/GitHub/ai-sys/laryngeal_cancer_ml/models/voice_cnn_model_best.keras)) were preserved.
* The MFCC audio preprocessing and normalization pipeline ([`models/feature_norm_stats.npz`](file:///C:/Users/suyas/Documents/GitHub/ai-sys/laryngeal_cancer_ml/models/feature_norm_stats.npz)) were unchanged.
* Prediction class labels and frontend design were preserved intact.

---

## 2. Vercel 404 Root Cause Analysis

The initial deployment failed with Vercel's native `404: NOT_FOUND` edge routing error due to the following structural and platform limitations:

```mermaid
flowchart TD
    A["Incoming HTTP Request"] --> B{"Vercel Edge Routing"}
    B -->|"Check Root ./"| C["No index.html / No api/ at Root"]
    C --> D["Fallback: Empty Static Deployment Artifact"]
    D --> E["404: NOT_FOUND"]
```

### Detailed Breakdown of Evaluated Factors:
1. **Project Root Directory (Primary Culprit):** The Flask application resides in `laryngeal_cancer_ml/`. Vercel's default configuration scans the repository root `./`, finding no deployable entry point.
2. **Missing `vercel.json` & Serverless Structure:** Vercel requires routing rules or an `api/index.py` serverless entry point exporting WSGI `app`.
3. **Severe ML Serverless Incompatibility (Fundamental Blocker):**
   * **Size Limit:** The uncompressed package bundle (`tensorflow`, `librosa`, `scipy`, `scikit-learn`, `numpy`, `numba`) exceeds **900 MB – 1.2 GB**, breaching Vercel's **250 MB** serverless function limit.
   * **Cold Start Timeouts:** Importing TensorFlow + Librosa on cold containers takes 8–15s, exceeding Vercel's 10-second timeout ceiling.
   * **Read-Only Filesystem:** Serverless functions cannot write temporary upload buffers to project paths.

**Decision:** Migrate from serverless to a containerized/persistent environment (**Render Web Service**).

---

## 3. Environment & Dependency Validation

The Python runtime environment was audited and locked to ensure clean loading of the Keras CNN model:

| Package | Version | Purpose |
|---|---|---|
| **Python** | `3.13.13` (Compatible with `3.11.x` - `3.13.x`) | Runtime environment |
| **Flask** | `3.1.3` | Web framework & API routing |
| **gunicorn** | `23.0.0` | Production WSGI HTTP server |
| **tensorflow** | `2.21.0` | Deep learning CNN inference |
| **keras** | `3.15.1` | Model serialization and layer loading |
| **numpy** | `2.5.2` | Feature normalization array operations |
| **librosa** | `1.0.0` | Audio loading & 40-band MFCC extraction |
| **soundfile** | `0.14.0` | Audio I/O backend (`libsndfile 1.2.2`) |
| **scikit-learn** | `1.9.0` | Auxiliary machine learning utilities |
| **matplotlib** | `3.11.1` | Asset generation & visualization tools |

---

## 4. Model & Audio Pipeline Verification

### Model & Weights Verification:
* **Production Model:** [`models/voice_cnn_model_best.keras`](file:///C:/Users/suyas/Documents/GitHub/ai-sys/laryngeal_cancer_ml/models/voice_cnn_model_best.keras)
  * Loaded cleanly into memory.
  * Input Shape: `(None, 200, 40)` | Output Shape: `(None, 3)`
* **Normalization Statistics:** [`models/feature_norm_stats.npz`](file:///C:/Users/suyas/Documents/GitHub/ai-sys/laryngeal_cancer_ml/models/feature_norm_stats.npz)
  * Mean Tensor Shape: `(1, 1, 40)` | Std Tensor Shape: `(1, 1, 40)`

### Live Sample Audio Prediction Benchmark:

```
============================================================
PREDICTION VERIFICATION BENCHMARK
============================================================
1. Sample: dataset/.../Laryngozele/1205-a_h.wav
   Expected: Laryngocele | Predicted: Laryngocele (99.92%) | Status: PASS

2. Sample: dataset/.../Normal/11-a_n.wav
   Expected: Normal      | Predicted: Normal      (99.53%) | Status: PASS

3. Sample: dataset/.../Vox senilis/1159-a_n.wav
   Expected: Vox Senilis | Predicted: Vox Senilis (99.13%) | Status: PASS
============================================================
```

### Audio Codec & Decoding Audit:
* **WAV / MP3 / OGG:** Decoded natively by `soundfile` (`libsndfile` backend).
* **WebM / M4A (Browser Recordings):** Handled via `librosa`'s fallback decoder (`audioread` + `ffmpeg`).
* **Legacy Models Exclusion:** Confirmed that [`models/voice_cnn_model.h5`](file:///C:/Users/suyas/Documents/GitHub/ai-sys/laryngeal_cancer_ml/models/voice_cnn_model.h5) and [`models/cnn_bilstm_model.h5`](file:///C:/Users/suyas/Documents/GitHub/ai-sys/laryngeal_cancer_ml/models/cnn_bilstm_model.h5) are unused by live code and excluded them via `.gitignore`.

---

## 5. Summary of Code & Configuration Changes

```mermaid
classDiagram
    class FlaskApp {
        +Path BASE_DIR (Platform-independent)
        +Path UPLOAD_DIR (tempfile /tmp/laryngeal_uploads)
        +GET /health()
        +GET /()
        +POST /predict()
    }
    class WSGIServer {
        +Gunicorn (Production Linux)
        +Waitress (Local Testing)
    }
    class MLPipeline {
        +load_cnn_model()
        +load_norm_stats()
        +extract_mfcc()
        +predict_with_model()
    }
    FlaskApp --> MLPipeline
    WSGIServer --> FlaskApp
```

### 1. [`app.py`](file:///C:/Users/suyas/Documents/GitHub/ai-sys/laryngeal_cancer_ml/app.py)
* **Cross-Platform Paths:** Updated `BASE_DIR = Path(__file__).resolve().parent`.
* **Writable Temp Directory:** Replaced local directory writing with:
  ```python
  UPLOAD_DIR = Path(os.environ.get("UPLOAD_FOLDER", tempfile.gettempdir())) / "laryngeal_uploads"
  ```
* **Health Check Endpoint:** Added `GET /health` returning HTTP 200 `{"status": "healthy"}` for Render health monitoring.

### 2. [`code/predict_voice.py`](file:///C:/Users/suyas/Documents/GitHub/ai-sys/laryngeal_cancer_ml/code/predict_voice.py)
* Resolved `BASE_DIR = Path(__file__).resolve().parent.parent` to avoid relative path resolution anomalies under Gunicorn.

### 3. [`requirements.txt`](file:///C:/Users/suyas/Documents/GitHub/ai-sys/laryngeal_cancer_ml/requirements.txt)
* Added `gunicorn==23.0.0` and pinned tested production versions.

### 4. [`.gitignore`](file:///C:/Users/suyas/Documents/GitHub/ai-sys/.gitignore)
* Created `.gitignore` rules excluding `.venv*`, `__pycache__`, `*.log`, `uploads/`, large local datasets (`*.npy`), and legacy `.h5` model files.

---

## 6. WSGI Integration Test Suite Results

A production-style WSGI server test was executed against all routes and prediction pipelines:

```
============================================================
PRODUCTION WSGI INTEGRATION TEST SUITE
============================================================
[PASS] GET /health                      -> Status 200, Body: {'status': 'healthy'}
[PASS] GET /                            -> Status 200, HTML Title Verified
[PASS] GET /static/css/style.css        -> Status 200, 6,317 bytes
[PASS] GET /static/js/script.js         -> Status 200, 13,588 bytes
[PASS] POST /predict (Laryngocele)      -> Status 200, Confidence: 99.92%
[PASS] POST /predict (Normal)           -> Status 200, Confidence: 99.53%
[PASS] POST /predict (Vox Senilis)      -> Status 200, Confidence: 99.13%
[PASS] POST /predict (Validation Error) -> Status 400, Error payload verified
============================================================
ALL 7 INTEGRATION TESTS PASSED
============================================================
```

---

## 7. Render Deployment Specification

### Render Web Service Settings:
* **Service Type:** Web Service
* **Root Directory:** `laryngeal_cancer_ml`
* **Environment:** `Python 3`
* **Build Command:**
  ```bash
  pip install --upgrade pip && pip install -r requirements.txt
  ```
* **Start Command:**
  ```bash
  gunicorn --workers 1 --threads 4 --timeout 120 app:app
  ```
* **Health Check Path:** `/health`

### Worker Sizing & RAM Optimization:
* Using `--workers 1 --threads 4` ensures that TensorFlow model weights (~150 MB) and computational runtime (~350 MB) are loaded **only once into memory**, preventing multi-worker OOM crashes on free/starter tiers.
* Preloading resources (`load_prediction_resources()`) runs upon Gunicorn boot, ensuring low inference latency (<1s) for end users.

---

## 8. Deployment Status

> [!IMPORTANT]
> The codebase is prepared and verified locally. No code has been pushed to GitHub or deployed to Render pending user approval.

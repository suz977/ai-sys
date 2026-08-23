# Render Deployment & Audio Processing Fix Guide

**Project:** Voice-Based Laryngeal Screening Application  
**Repository:** `https://github.com/suz977/ai-sys`  
**Application Directory:** `laryngeal_cancer_ml/`  
**Architecture:** Flask 3.1.3 + TensorFlow 2.21 CNN + Librosa MFCC + FFmpeg Audio Conversion + Gunicorn WSGI  
**Date:** 2026-08-23  

---

## 1. Executive Summary

This guide documents the root cause analysis and resolution of the **M4A / Browser Audio decoding failure** on Render, and provides instructions for building, verifying, and testing the application in production.

All machine learning core integrity constraints were preserved:
* CNN model weights ([`models/voice_cnn_model_best.keras`](file:///C:/Users/suyas/Documents/GitHub/ai-sys/laryngeal_cancer_ml/models/voice_cnn_model_best.keras)) are unmodified.
* Normalization statistics ([`models/feature_norm_stats.npz`](file:///C:/Users/suyas/Documents/GitHub/ai-sys/laryngeal_cancer_ml/models/feature_norm_stats.npz)) are unmodified.
* MFCC feature extraction parameters (40 bands, 22050 Hz sampling rate, 200 time-step padding) and class labels (`Normal`, `Laryngocele`, `Vox Senilis`) remain intact.

---

## 2. Root Cause Analysis: M4A Processing Failure

When uploading or recording `.m4a` audio, the application returned:
`"Unable to process the audio file."`

### Root Cause Breakdown:
1. **Backend Codec Incompatibility (`soundfile` / `libsndfile`):**
   * Python's `soundfile` library relies on `libsndfile`, which natively lacks AAC/M4A decoders and certain WebM Opus containers.
2. **Missing System FFmpeg on Render:**
   * When `soundfile` fails on `.m4a`, `librosa` attempts to fall back to `audioread`.
   * `audioread` requires an external `ffmpeg` binary on the system `PATH`. On Render's standard native Python environment, `ffmpeg` is not installed by default in `/usr/bin/` or `/usr/local/bin/`.
3. **Generic Error Masking:**
   * In `app.py`, catching `Exception` in audio loading returned a generic `ValueError("Unable to process the audio file.")`, hiding the underlying `LibsndfileError` / `NoBackendError` from debugging.

---

## 3. Audio Conversion Architecture

A standardized conversion layer was implemented in [`code/audio_utils.py`](file:///C:/Users/suyas/Documents/GitHub/ai-sys/laryngeal_cancer_ml/code/audio_utils.py):

```mermaid
flowchart TD
    A["User Audio Input (.wav / .mp3 / .m4a / .webm / .ogg)"] --> B["Save to Secure Temp File (/tmp/laryngeal_uploads/...)"]
    B --> C["FFmpeg Standardization Layer"]
    C --> D["Standardized WAV: PCM 16-bit, Mono (1ch), 22050 Hz"]
    D --> E["Quality & Duration Validation (duration >= 3s, RMS > 1e-5)"]
    E --> F["MFCC Feature Extraction (40 bands, len=200)"]
    F --> G["CNN Inference (voice_cnn_model_best.keras)"]
    G --> H["JSON Response: Prediction & Confidence Probabilities"]
    H --> I["Finally Block: Delete Temp Input & Temp Converted WAV"]
```

### Conversion Specifications:
* **Audio Codec:** `pcm_s16le` (16-bit signed PCM)
* **Channels:** `1` (Mono)
* **Sampling Rate:** `22050` Hz
* **Container:** Force `wav` (`-f wav`)
* **FFmpeg Command:**
  ```bash
  ffmpeg -y -hide_banner -loglevel error -i <input_path> -vn -ac 1 -ar 22050 -c:a pcm_s16le -f wav <output_wav_path>
  ```

---

## 4. Render FFmpeg Installation Strategy

To ensure FFmpeg is guaranteed to be available on Render without requiring root/sudo privileges:

1. **`imageio-ffmpeg==0.6.0` in [`requirements.txt`](file:///C:/Users/suyas/Documents/GitHub/ai-sys/laryngeal_cancer_ml/requirements.txt):**
   * Ships precompiled, platform-specific static FFmpeg binaries for Linux x86_64, Windows, and macOS directly inside the Python wheel.
2. **Multi-Strategy Executable Discovery in [`code/audio_utils.py`](file:///C:/Users/suyas/Documents/GitHub/ai-sys/laryngeal_cancer_ml/code/audio_utils.py):**
   * Checks `FFMPEG_BINARY` / `FFMPEG_PATH` environment variables.
   * Checks system `PATH` via `shutil.which("ffmpeg")`.
   * Resolves binary from `imageio_ffmpeg.get_ffmpeg_exe()`.
   * Automatically adds the binary's directory to `os.environ["PATH"]`.
3. **Build Script [`build.sh`](file:///C:/Users/suyas/Documents/GitHub/ai-sys/laryngeal_cancer_ml/build.sh):**
   * Automatically tests `audio_utils.check_ffmpeg_version()` during build.
   * Includes an automatic fallback to download the static Linux binary if needed.

---

## 5. Render Web Service Configuration

In your **Render Dashboard** (`https://dashboard.render.com/`):

| Setting | Value |
|---|---|
| **Service Type** | Web Service |
| **Name** | `laryngeal-cancer-screener` (or your choice) |
| **Root Directory** | `laryngeal_cancer_ml` |
| **Runtime** | `Python 3` |
| **Build Command** | `chmod +x build.sh && ./build.sh` *(or `pip install --upgrade pip && pip install -r requirements.txt`)* |
| **Start Command** | `gunicorn --workers 1 --threads 4 --timeout 120 app:app` |
| **Health Check Path** | `/health` |

---

## 6. API & Endpoint Verification Commands

You can verify your deployed Render service using `curl`:

### 1. Health Check
```bash
curl -X GET "https://<your-render-subdomain>.onrender.com/health"
```
*Expected Response (HTTP 200):*
```json
{
  "ffmpeg": "/.../ffmpeg: ffmpeg version 7.1...",
  "model_loaded": true,
  "status": "healthy"
}
```

### 2. Predict with Uploaded M4A Audio
```bash
curl -X POST "https://<your-render-subdomain>.onrender.com/predict" \
  -F "audio=@sample_voice.m4a" \
  -F "source=upload"
```
*Expected Response (HTTP 200):*
```json
{
  "confidence": 99.53,
  "duration": 4.46,
  "filename": "sample_voice.m4a",
  "prediction": "Normal",
  "probabilities": {
    "Laryngocele": 0.42,
    "Normal": 99.53,
    "Vox Senilis": 0.05
  },
  "success": true
}
```

### 3. Predict with Browser-Recorded Audio
```bash
curl -X POST "https://<your-render-subdomain>.onrender.com/predict" \
  -F "audio=@recording.webm" \
  -F "source=recording"
```

### 4. Test Error Handling (Invalid Format)
```bash
curl -X POST "https://<your-render-subdomain>.onrender.com/predict" \
  -F "audio=@invalid.txt" \
  -F "source=upload"
```
*Expected Response (HTTP 400):*
```json
{
  "error": "Unsupported file type. Please upload a WAV, MP3, M4A, WebM, or OGG file.",
  "success": false
}
```

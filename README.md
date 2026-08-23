# Voice-Based Laryngeal Pathology Screening System
## Complete Project Architecture, Medical Foundation & Engineering Guide

---

## 1. Executive Summary & Purpose

The **Voice-Based Laryngeal Pathology Screening System** is an end-to-end artificial intelligence (AI) platform that analyzes short audio voice recordings to detect acoustic biomarkers associated with voice and vocal cord disorders. 

Using acoustic feature extraction (**Mel-Frequency Cepstral Coefficients - MFCC**) combined with a **Convolutional Neural Network (CNN)**, the system classifies a user's voice into three categories:
1. **Normal**: Healthy vocal cords and normal acoustic resonance.
2. **Laryngocele**: Pathological air- or fluid-filled dilation of the laryngeal saccule causing hoarseness, turbulence, and irregular vocal cord vibration.
3. **Vox Senilis** (Presbyphonia): Age-related vocal cord atrophy and bowing leading to breathiness, instability, and diminished harmonic energy.

The system is deployed as a cloud-ready web application featuring a modern web user interface (supporting live microphone recording and file upload), an automated audio standardization pipeline powered by **FFmpeg**, and an optimized **TensorFlow/Keras** deep learning inference engine.

```
+----------------------------------------------------------------------------------------------------+
|                                    END-TO-END PIPELINE OVERVIEW                                    |
+----------------------------------------------------------------------------------------------------+
|                                                                                                    |
|  [ User Voice Input ]                                                                              |
|         │                                                                                          |
|         ├─► Live Mic Recording (Browser MediaRecorder: M4A / WebM / OGG)                           |
|         └─► File Upload (WAV, MP3, M4A, WebM, OGG, WhatsApp Voice Notes)                           |
|         │                                                                                          |
|         ▼                                                                                          |
|  [ Flask REST API (`/predict`) ]                                                                   |
|         │                                                                                          |
|         ├─► UUID-based temp file creation (Isolated from client filename)                          |
|         │                                                                                          |
|         ▼                                                                                          |
|  [ FFmpeg Audio Transcoding Engine ]                                                               |
|         │                                                                                          |
|         ├─► Standardizes to 22,050 Hz, 16-bit PCM, Mono WAV Container                              |
|         ├─► Non-interactive execution (`-nostdin`, `-vn`, `-sn`, `-dn`)                            |
|         └─► Hard 20-second timeout protection                                                      |
|         │                                                                                          |
|         ▼                                                                                          |
|  [ Audio Quality & Signal Validation ]                                                             |
|         │                                                                                          |
|         ├─► Duration check (Must be between 3.0s and 30.0s)                                        |
|         └─► RMS energy check (Rejects empty, silent, or background-only recordings)                |
|         │                                                                                          |
|         ▼                                                                                          |
|  [ Acoustic Feature Extraction (MFCC) ]                                                            |
|         │                                                                                          |
|         ├─► Trims silence & extracts 40 Mel-Frequency Cepstral Coefficients                        |
|         ├─► Zero-pads or truncates to fixed 200 time steps -> Shape: (200, 40)                    |
|         └─► Z-score feature normalization using precomputed dataset statistics                     |
|         │                                                                                          |
|         ▼                                                                                          |
|  [ 1D Convolutional Neural Network (CNN) ]                                                         |
|         │                                                                                          |
|         ├─► 3 Conv1D feature extractor blocks with BatchNormalization & SpatialDropout             |
|         ├─► Global Average Pooling & Dense classification layer                                    |
|         └─► Direct eager execution `model(x, training=False)` (Single-core CPU optimized)          |
|         │                                                                                          |
|         ▼                                                                                          |
|  [ Clinical Screening Result & Probability Distribution ]                                          |
|         │                                                                                          |
|         └─► JSON Response: Prediction ("Normal", "Laryngocele", "Vox Senilis") + % Confidence      |
|                                                                                                    |
+----------------------------------------------------------------------------------------------------+
```

---

## 2. Medical Background Explained in Plain English

### How Does the Human Voice Work?
Inside your throat sits the **larynx** (voice box), which contains two muscular bands called **vocal cords** (vocal folds). When you breathe, your vocal cords open. When you speak or sing, they close and vibrate as air from your lungs passes through them. 

Healthy vocal cords vibrate symmetrically, smoothly, and at regular frequencies (like a perfectly tuned guitar string). When there is a physical deformity, cyst, or age-related thinning in the vocal cords, the vibration becomes irregular, turbulent, and noisy. These subtle irregularities can be captured by acoustic signal processing long before they become visible without invasive endoscopy.

```
       HEALTHY VOCAL CORDS                         LARYNGOCELE                          VOX SENILIS (PRESBYPHONIA)
   (Smooth, complete closure)             (Bulging pouch / airway mass)               (Bowed, thinned vocal folds)
   
          ┌─────────┐                              ┌─────────┐                              ┌─────────┐
          │  /   \  │                              │  / (O)\ │  <-- Mass/Pouch              │  / ( ) \│  <-- Incomplete
          │ |     | │                              │ |  \  / │                              │ |   |   |│      closure gap
          │  \   /  │                              │  \   /  │                              │  \ ( ) /│
          └─────────┘                              └─────────┘                              └─────────┘
      Symmetric vibration                     Turbulent, hoarse flow                     Breathy, weak acoustic energy
```

### The Three Voice Categories
1. **Normal (Healthy Voice)**:
   - *Physical State*: Vocal folds are smooth, pliable, and make complete contact during phonation.
   - *Acoustic Characteristics*: Stable pitch, high harmonic-to-noise ratio, consistent energy across fundamental frequencies.
2. **Laryngocele**:
   - *Physical State*: An abnormal dilation or enlargement of the laryngeal saccule (an air- or fluid-filled pocket inside the larynx). It presses against the vocal folds or obstructs the airway.
   - *Acoustic Characteristics*: Stridor (high-pitched wheezing), vocal roughness, sudden pitch breaks, severe acoustic turbulence, and suppressed high-frequency harmonics.
3. **Vox Senilis (Presbyphonia)**:
   - *Physical State*: Natural thinning, atrophy, and loss of collagen/elastic fibers in the vocal cords due to aging. The vocal cords "bow" outward, leaving an oval gap in the center even when closed.
   - *Acoustic Characteristics*: Breathiness (unphonated air escaping through the gap), reduced vocal intensity (quieter voice), higher fundamental frequency in elderly men, lower fundamental frequency in elderly women, and vocal instability (tremor).

---

## 3. How the Machine Learning Pipeline Works (Step-by-Step)

### Step 1: Acoustic Feature Extraction via MFCC (Mel-Frequency Cepstral Coefficients)
Human ears do not perceive pitch linearly. A frequency change from 100 Hz to 200 Hz sounds very dramatic to us, but the same 100 Hz change between 10,000 Hz and 10,100 Hz is almost imperceptible.

To mimic human biological hearing, the system converts raw audio waveforms into **MFCCs**:
1. **Framing & Windowing**: The audio signal is divided into short 25 ms overlapping frames and multiplied by a **Hamming window** to prevent spectral leakage.
2. **Fast Fourier Transform (FFT)**: Converts each time-domain frame into a frequency-domain spectrum (showing which frequencies are present).
3. **Mel Filterbank**: Applies triangular bandpass filters spaced along the nonlinear **Mel scale**:
   $$m = 2595 \log_{10}\left(1 + \frac{f}{700}\right)$$
4. **Logarithm Calculation**: Calculates the log of the filterbank energies (mimicking human loudness perception).
5. **Discrete Cosine Transform (DCT)**: Compresses the filterbank energies into **40 cepstral coefficients**, separating vocal tract resonance (the filter) from vocal cord vibration (the source).
6. **Temporal Standardization**: Each sample is aligned to a uniform dimension of **200 time steps**. If the audio produces fewer than 200 frames, it is zero-padded; if longer, it is cropped to 200 frames. This produces a consistent 2D numerical matrix of shape `(200, 40)`.

```
Raw Voice Waveform (1D Array)
    │
    ▼
Short-Time Fourier Transform (STFT)
    │
    ▼
Mel Filterbank Mapping (Nonlinear Human Hearing Scale)
    │
    ▼
Log Power Spectrum & Discrete Cosine Transform (DCT)
    │
    ▼
2D Acoustic Fingerprint Matrix: Shape (200, 40)  [200 Time Windows x 40 MFCC Coefficients]
```

### Step 2: Feature Normalization (Z-Score Standardization)
To ensure the deep learning model is not biased by varying microphone sensitivity, recording distances, or ambient loudness, the extracted MFCC matrix is standardized using precomputed dataset statistics:
$$X_{\text{norm}} = \frac{X - \mu}{\sigma}$$
- $\mu$ (**Mean vector**) and $\sigma$ (**Standard deviation vector**) were calculated exclusively from the training dataset and saved to `models/feature_norm_stats.npz`.

---

## 4. Deep Learning Model Architecture (1D CNN)

The classification engine is a deep **1D Convolutional Neural Network** built with TensorFlow/Keras. It treats the `(200, 40)` acoustic matrix as a temporal sequence of 200 time steps with 40 spectral features each:

```
INPUT TENSOR: (Batch Size, 200, 40) - Float32
  │
  ├─► [Block 1]: Conv1D (64 filters, kernel=5, ReLU, same padding)
  │              BatchNormalization()
  │              MaxPooling1D (pool_size=2) -> Reduces sequence to 100
  │              SpatialDropout1D (rate=0.20)
  │
  ├─► [Block 2]: Conv1D (128 filters, kernel=5, ReLU, same padding)
  │              BatchNormalization()
  │              MaxPooling1D (pool_size=2) -> Reduces sequence to 50
  │              SpatialDropout1D (rate=0.25)
  │
  ├─► [Block 3]: Conv1D (256 filters, kernel=3, ReLU, same padding)
  │              BatchNormalization()
  │              MaxPooling1D (pool_size=2) -> Reduces sequence to 25
  │              SpatialDropout1D (rate=0.30)
  │
  ├─► [Pooling]: GlobalAveragePooling1D() -> Compresses sequence to 256-D vector
  │
  ├─► [Dense 1]: Dense (128 units, ReLU, L2 regularizer=1e-4)
  │              Dropout (rate=0.50)
  │
  └─► [Output] : Dense (3 units, Softmax Activation)
                 └── Returns probabilities for [Normal, Laryngocele, Vox Senilis]
```

### Why This Architecture Works for Voice Screening:
- **Hierarchical Feature Extraction**: The initial convolution block captures short micro-tremors (jitter and shimmer); deeper blocks capture macro-patterns across several seconds of speech.
- **Batch Normalization**: Stabilizes training and prevents internal covariate shift.
- **Spatial Dropout & L2 Regularization**: Prevents overfitting on specific patient voices or background noise signatures.
- **Global Average Pooling**: Replaces massive fully-connected layers, drastically reducing parameter count and making the model lightning-fast on CPU servers.

---

## 5. Comprehensive Bug History & Engineering Solutions

During development and cloud deployment, three major failure modes were identified and resolved. Here is the complete breakdown of each issue:

---

### Issue 1: Multi-Format Audio Incompatibility & WhatsApp Voice Notes

#### The Problem:
- In real-world screening, patients record voice using diverse devices: iPhones (which record in `.m4a` / AAC), Android phones (recording in `.webm` or `.ogg`), WhatsApp voice notes (`WhatsApp Ptt ...mp3` or `.ogg` Opus format), and traditional `.wav` files.
- Python audio libraries like `scipy.io.wavfile` or basic `soundfile` fail when reading non-standard container formats, variable bitrates (VBR), or 48 kHz compressed streams.

#### How It Was Solved:
1. Created `code/audio_utils.py` with an automated **FFmpeg standardization engine** (`convert_audio_to_standard_wav`).
2. Regardless of whether the incoming file is MP3, M4A, WebM, OGG Opus, AAC, or raw WAV, FFmpeg transcodes it into a pristine standardized format:
   - **Container**: WAV (PCM)
   - **Sample Rate**: Exactly `22,050 Hz`
   - **Channels**: Mono (`-ac 1`)
   - **Bit Depth**: 16-bit little-endian (`pcm_s16le`)
3. Implemented smart MIME-type and extension detection in `app.py` (`resolve_file_extension`) to handle browser blobs without file extensions.

---

### Issue 2: Production FFmpeg Subprocess Hang on WhatsApp Audio

#### The Problem:
- When deployed on Render (Linux container running Gunicorn), uploading a WhatsApp audio file (`WhatsApp Ptt 2026-08-23 at 23.20.53.mp3`) caused the `/predict` endpoint to hang indefinitely immediately after logging:
  ```text
  12:30:31 [INFO] laryngeal_app: Audio file received: filename='WhatsApp Ptt ...mp3', mimetype='audio/mpeg'
  ```
- No subsequent logs were emitted, no error was raised, and the client eventually timed out with an HTTP 504 / 502 Bad Gateway.

#### The Root Cause:
1. **Interactive Standard Input Inheritance**: In Gunicorn worker processes on Linux, `sys.stdin` is attached to a closed file descriptor or `/dev/null`. When FFmpeg was invoked without `-nostdin` and without `stdin=subprocess.DEVNULL`, FFmpeg's internal terminal controller attempted to read stdin to listen for interactive keystrokes (such as `q` to quit or `?` for help). This caused the subprocess to block indefinitely waiting for input.
2. **Embedded Metadata / Artwork Streams**: WhatsApp MP3s contain ID3 tags, variable bitrate headers, and embedded artwork streams that can cause FFmpeg to attempt multi-stream demuxing.
3. **No Process Timeout Protection**: If FFmpeg paused, the Flask worker hung forever until killed by the cloud host.

#### How It Was Solved:
1. **Non-Interactive FFmpeg Flags**: Added `-nostdin`, `-y` (overwrite output), `-hide_banner`, `-loglevel error`, `-vn` (ignore video/artwork), `-sn` (ignore subtitles), `-dn` (ignore data), and `stdin=subprocess.DEVNULL` to `subprocess.run()`.
2. **Hard 20-Second Subprocess Timeout**: Added `timeout=20` to `subprocess.run()`. If a file ever hangs, the subprocess is killed immediately, temporary files are removed, and an explicit `AudioConversionTimeoutError` is raised.
3. **HTTP 400 Timeout Response**: Structured error handling to return:
   ```json
   {
     "success": false,
     "error": "Audio conversion timed out. Please try another audio file."
   }
   ```
4. **11-Stage Granular Diagnostic Logging**: Instrumented the complete request lifecycle:
   - `Stage (a)`: Temporary file written
   - `Stage (b)`: FFmpeg executable resolved
   - `Stage (c)`: FFmpeg conversion started
   - `Stage (d)`: FFmpeg conversion completed
   - `Stage (e)`: Converted WAV validation started
   - `Stage (f)`: Duration detection completed
   - `Stage (g)`: MFCC extraction started
   - `Stage (h)`: MFCC extraction completed
   - `Stage (i)`: CNN inference started
   - `Stage (j)`: CNN inference completed
   - `Stage (k)`: Response generated

---

### Issue 3: Production TensorFlow CNN Inference Hang on Render

#### The Problem:
- After resolving the FFmpeg issue, production logs reached:
  ```text
  Stage (g): MFCC extraction started
  Stage (h): MFCC extraction completed in 9.283s: shape=(200, 40)
  Stage (i): CNN inference started
  ```
  After Stage (i), the server once again hung indefinitely without reaching Stage (j) or returning an HTTP response.

#### The Root Cause:
1. **Keras `model.predict()` Thread Deadlock in Multi-Threaded Gunicorn**:
   - Production Render runs `gunicorn --workers 1 --threads 4 --timeout 120 app:app`.
   - `model.predict()` is built for large datasets and initializes internal `tf.data.Dataset` iterators, generator workers, and an asynchronous `predict_function`.
   - In a multi-threaded Gunicorn worker (`--threads 4`), `model.predict()` hits internal threading mutexes and context locks across non-main Python threads.
2. **OpenMP Thread Thrashing in Cloud Containers**:
   - TensorFlow automatically inspects the physical host machine's hardware. On shared cloud hypervisors (like Render/AWS), the host machine typically has 64 to 128 CPU cores.
   - TensorFlow attempted to spawn 64+ intra-op thread pools. On a container constrained to 0.5–1 CPU, 64 OpenMP threads entered spin-locks and barrier synchronization deadlocks.
3. **Cold Model Initialization**:
   - Without an initial forward pass at startup, the very first user HTTP request bore the penalty of C++ graph compilation and weight tracing inside a worker thread.

#### How It Was Solved:
1. **Direct Eager Execution Callable**: Replaced `model.predict(features)` with:
   ```python
   raw_output = model(features, training=False)
   probabilities = raw_output.numpy()[0]
   ```
   Direct callable execution bypasses `tf.data.Dataset`, eliminates generator overhead, executes eagerly on the calling thread, and runs in **`7.67 ms`** (over 6x faster than `predict()`).
2. **Configured Conservative Single-Threaded CPU Parallelism**:
   Configured environment variables and TensorFlow settings before initialization:
   ```python
   os.environ["OMP_NUM_THREADS"] = "1"
   os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
   os.environ["TF_NUM_INTEROP_THREADS"] = "1"
   os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

   tf.config.threading.set_intra_op_parallelism_threads(1)
   tf.config.threading.set_inter_op_parallelism_threads(1)
   ```
3. **Application Startup Model Warm-Up**:
   In `load_prediction_resources()`, added a dummy forward pass during container boot:
   ```python
   dummy_input = np.zeros((1, 200, 40), dtype=np.float32)
   _ = MODEL(dummy_input, training=False)
   ```
   This ensures all weight graphs and C++ kernels are loaded into RAM before the server accepts traffic.

---

## 6. End-to-End Benchmark & Verification

Using the real-world WhatsApp audio recording (`WhatsApp Ptt 2026-08-23 at 23.20.53.mp3`, size `148,245 bytes`, duration `11.19s`):

```text
================================================================================
                    LOCAL BENCHMARK TIMING BREAKDOWN
================================================================================
1. FFmpeg Audio Transcoding (to 22050 Hz Mono WAV):     64.25 ms  (0.0643 s)
2. Audio Duration & RMS Energy Validation:               1.20 ms  (0.0012 s)
3. MFCC Feature Extraction (Shape: 200x40):            761.79 ms  (0.7618 s)
4. Deep Learning CNN Inference:                          7.67 ms  (0.0077 s)
--------------------------------------------------------------------------------
TOTAL END-TO-END PIPELINE LATENCY:                     834.91 ms  (0.8349 s)
================================================================================
PREDICTION RESULT: Normal (Healthy Voice)
CONFIDENCE:        100.00%
PROBABILITIES:     Normal: 99.9992% | Laryngocele: 0.0007% | Vox Senilis: 0.0001%
================================================================================
```

---

## 7. Complete Project Directory Structure & Responsibilities

```text
laryngeal_cancer_ml/
├── app.py                      # Flask web application server, routes, error handlers, and lifecycle hooks
├── build.sh                    # Render cloud deployment build script with automated FFmpeg binary installation
├── requirements.txt            # Python dependencies (gunicorn, flask, tensorflow, librosa, soundfile, etc.)
├── .gitignore                  # Git ignore rules (protecting temp uploads, logs, and build artifacts)
│
├── code/                       # Core ML & Audio Processing modules
│   ├── audio_utils.py          # FFmpeg transcoding, binary resolution, duration & RMS audio validation
│   ├── predict_voice.py        # MFCC feature extraction, model loading, normalization, and CNN inference
│   ├── test_pipeline.py        # Automated 21-case test suite (WAV, MP3, M4A, WebM, OGG, WhatsApp, timeouts)
│   ├── train_cnn.py            # CNN model definition, training loop, class weighting, and model checkpointing
│   ├── extract_features.py     # Batch dataset MFCC feature extraction script
│   └── augment_dataset.py      # Audio augmentation (pitch shift, time stretch) for balancing dataset
│
├── models/                     # Trained machine learning artifacts
│   ├── voice_cnn_model_best.keras  # Best performing trained CNN model weights
│   └── feature_norm_stats.npz      # Precomputed training feature mean and standard deviation vectors
│
├── templates/                  # Frontend HTML
│   └── index.html              # Interactive web interface for recording and file upload
│
├── static/                     # Frontend UI assets
│   ├── css/style.css           # Modern clinical dashboard styling, responsive layout, dark/light accents
│   └── js/main.js              # Web Audio API microphone recording, live waveform visualizer, AJAX caller
│
└── docs/                       # Research and deployment documentation
    ├── RENDER_DEPLOYMENT_GUIDE.md  # Step-by-step production hosting and configuration manual
    ├── research_paper_draft.md     # Academic research paper draft documenting the methodology
    └── PROJECT_COMPLETE_GUIDE.md   # This master guide
```

---

## 8. API Reference Guide

### 1. Health Check
- **Endpoint**: `GET /health`
- **Description**: Verifies model memory residency and FFmpeg executable availability.
- **Response** (`200 OK`):
  ```json
  {
    "status": "healthy",
    "model_loaded": true,
    "ffmpeg": "/usr/bin/ffmpeg: ffmpeg version 7.1..."
  }
  ```

### 2. Voice Screening Prediction
- **Endpoint**: `POST /predict`
- **Content-Type**: `multipart/form-data`
- **Parameters**:
  - `audio` (File): Audio recording file (WAV, MP3, M4A, WebM, OGG).
  - `source` (String, Optional): `"upload"` or `"recording"`.
- **Successful Response** (`200 OK`):
  ```json
  {
    "success": true,
    "filename": "WhatsApp_Ptt_2026-08-23_at_23.20.53.mp3",
    "duration": 11.19,
    "prediction": "Normal",
    "confidence": 100.0,
    "probabilities": {
      "Normal": 100.0,
      "Laryngocele": 0.0,
      "Vox Senilis": 0.0
    }
  }
  ```
- **Error Response** (`400 Bad Request`):
  ```json
  {
    "success": false,
    "error": "Recording is too short (1.8s). Please record your voice for at least 3 seconds."
  }
  ```

---

## 9. Summary of Key Guarantees
- **Non-blocking Execution**: Every subprocess and model inference is bounded by strict timeouts and single-threaded CPU controls.
- **Resource Hygiene**: Every temporary audio file is strictly UUID-isolated and guaranteed to be deleted in `finally` blocks.
- **Zero Hallucination**: Probability calculations and class ordering directly reflect the trained softmax neural layer.

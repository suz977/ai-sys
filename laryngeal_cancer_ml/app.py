import logging
import os
from pathlib import Path
import sys
import tempfile
import uuid

# Configure conservative thread settings for CPU inference in containerized/multi-threaded WSGI
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException
from werkzeug.utils import secure_filename
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR / "code"))

from audio_utils import (
    AudioConversionError,
    AudioConversionTimeoutError,
    AudioValidationError,
    check_ffmpeg_version,
    convert_audio_to_standard_wav,
    load_and_validate_audio,
)
from predict_voice import (
    DEFAULT_MODEL_PATH,
    DEFAULT_NORM_PATH,
    load_cnn_model,
    load_norm_stats,
    predict_with_model,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("laryngeal_app")

UPLOAD_DIR = Path(os.environ.get("UPLOAD_FOLDER", tempfile.gettempdir())) / "laryngeal_uploads"
ALLOWED_EXTENSIONS = {"wav", "mp3", "m4a", "webm", "ogg"}
MIME_TO_EXT = {
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/wave": "wav",
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/mp4": "m4a",
    "audio/x-m4a": "m4a",
    "audio/m4a": "m4a",
    "audio/aac": "m4a",
    "audio/webm": "webm",
    "audio/ogg": "ogg",
    "application/ogg": "ogg",
}
MAX_UPLOAD_SIZE = 16 * 1024 * 1024

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_SIZE
app.config["UPLOAD_FOLDER"] = UPLOAD_DIR

MODEL = None
NORM_MEAN = None
NORM_STD = None
MODEL_LOAD_ERROR = None
FFMPEG_STATUS = None


def resolve_file_extension(filename: str | None, mimetype: str | None) -> str | None:
    if filename and "." in filename:
        ext = filename.rsplit(".", 1)[1].lower()
        if ext in ALLOWED_EXTENSIONS:
            return ext
    if mimetype:
        mime_clean = mimetype.split(";")[0].strip().lower()
        if mime_clean in MIME_TO_EXT:
            return MIME_TO_EXT[mime_clean]
    return None


def load_prediction_resources() -> None:
    global MODEL, NORM_MEAN, NORM_STD, MODEL_LOAD_ERROR, FFMPEG_STATUS

    try:
        MODEL = load_cnn_model(DEFAULT_MODEL_PATH)
        NORM_MEAN, NORM_STD = load_norm_stats(DEFAULT_NORM_PATH)
        # Warm-up model with dummy tensor to initialize C++ runtime and weights at startup
        dummy_input = np.zeros((1, 200, 40), dtype=np.float32)
        _ = MODEL(dummy_input, training=False)
        MODEL_LOAD_ERROR = None
        logger.info("CNN model and normalization stats loaded and warmed up successfully.")
    except Exception as exc:
        MODEL_LOAD_ERROR = exc
        logger.error(f"Failed to load model resources: {exc}", exc_info=True)

    try:
        FFMPEG_STATUS = check_ffmpeg_version()
        logger.info(f"FFmpeg verified: {FFMPEG_STATUS}")
    except Exception as exc:
        FFMPEG_STATUS = f"Unavailable: {exc}"
        logger.error(f"FFmpeg verification warning: {exc}")


def error_response(message: str, status_code: int = 400):
    return jsonify({"success": False, "error": message}), status_code


@app.errorhandler(HTTPException)
def handle_http_exception(exc: HTTPException):
    logger.warning("HTTP %s error: %s", exc.code, exc.description)
    return jsonify({"success": False, "error": exc.description or "Bad request"}), exc.code or 400


@app.errorhandler(Exception)
def handle_unhandled_exception(exc: Exception):
    logger.error("Unhandled server exception: %s", exc, exc_info=True)
    return jsonify({"success": False, "error": "An internal server error occurred. Please try again."}), 500


@app.get("/health")
def health():
    return (
        jsonify(
            {
                "status": "healthy" if MODEL_LOAD_ERROR is None else "degraded",
                "model_loaded": MODEL is not None,
                "ffmpeg": FFMPEG_STATUS,
            }
        ),
        200 if MODEL_LOAD_ERROR is None else 503,
    )


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/predict")
def predict():
    logger.info(
        "Predict request: method=%s, content_type=%s, content_length=%s, files_keys=%s, form_keys=%s",
        request.method,
        request.content_type,
        request.content_length,
        list(request.files.keys()),
        list(request.form.keys()),
    )

    if MODEL_LOAD_ERROR is not None or MODEL is None or NORM_MEAN is None or NORM_STD is None:
        logger.error("Predict request rejected: Model not loaded (%s)", MODEL_LOAD_ERROR)
        return error_response("The prediction model could not be loaded.", 503)

    # Locate uploaded file from request.files
    file = None
    for key in ("audio", "file", "audio_file", "voice"):
        if key in request.files:
            file = request.files[key]
            break

    if file is None and len(request.files) > 0:
        file = next(iter(request.files.values()))

    if not file or not file.filename:
        logger.warning("No audio file found in request.files (keys=%s)", list(request.files.keys()))
        return error_response("No audio file was uploaded.")

    mimetype = file.mimetype or getattr(file, "content_type", None)
    logger.info(
        "Audio file received: filename='%s', mimetype='%s'",
        file.filename,
        mimetype,
    )

    ext = resolve_file_extension(file.filename, mimetype)
    if not ext:
        logger.warning("Rejected unsupported file: filename='%s', mimetype='%s'", file.filename, mimetype)
        return error_response("Unsupported file type. Please upload a WAV, MP3, M4A, WebM, or OGG file.")

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    original_name = secure_filename(file.filename) or f"recording.{ext}"
    temp_input_path = UPLOAD_DIR / f"{uuid.uuid4().hex}.{ext}"
    temp_converted_wav = None
    source = request.form.get("source", "upload")

    try:
        file.save(temp_input_path)
        file_size = temp_input_path.stat().st_size
        if file_size == 0:
            logger.warning("Uploaded file '%s' was empty (0 bytes)", original_name)
            return error_response("The uploaded file is empty.")

        logger.info("Stage (a): Temporary file written: path=%s, size=%d bytes", temp_input_path.name, file_size)

        # Convert uploaded/recorded audio to standardized 22050 Hz 16-bit mono WAV using FFmpeg
        temp_converted_wav = convert_audio_to_standard_wav(temp_input_path)

        # Validate audio content and duration
        _audio, _sample_rate, duration = load_and_validate_audio(temp_converted_wav, source=source)

        # Run CNN prediction on the standardized audio
        result = predict_with_model(temp_converted_wav, MODEL, NORM_MEAN, NORM_STD)

        logger.info(
            "Stage (k): Response generated for '%s': prediction=%s, confidence=%.2f%%, duration=%.2fs",
            original_name,
            result["prediction"],
            result["confidence"],
            duration,
        )

        return jsonify(
            {
                "success": True,
                "filename": original_name,
                "duration": round(duration, 2),
                "prediction": result["prediction"],
                "confidence": round(result["confidence"], 2),
                "probabilities": {
                    label: round(value, 2) for label, value in result["probabilities"].items()
                },
            }
        )
    except AudioConversionTimeoutError as exc:
        logger.error("Audio conversion timed out for '%s': %s", original_name, exc)
        return error_response("Audio conversion timed out. Please try another audio file.", 400)
    except AudioValidationError as exc:
        logger.warning("Audio validation failed for '%s': %s", original_name, exc)
        return error_response(str(exc), 400)
    except AudioConversionError as exc:
        logger.error("Audio conversion failed for '%s': %s", original_name, exc, exc_info=True)
        return error_response("Unable to process this audio format. Please try WAV, MP3, or M4A.", 400)
    except Exception as exc:
        logger.error("Unexpected prediction exception for '%s': %s", original_name, exc, exc_info=True)
        return error_response("Unable to process this audio file. Please ensure the file is valid.", 500)
    finally:
        for p in (temp_input_path, temp_converted_wav):
            if p and p.exists():
                try:
                    p.unlink(missing_ok=True)
                except OSError as exc:
                    logger.debug("Failed to delete temp file %s: %s", p, exc)


load_prediction_resources()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)

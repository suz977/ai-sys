import logging
import os
from pathlib import Path
import sys
import tempfile
import uuid

from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR / "code"))

from audio_utils import (
    AudioConversionError,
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
MAX_UPLOAD_SIZE = 16 * 1024 * 1024

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_SIZE
app.config["UPLOAD_FOLDER"] = UPLOAD_DIR

MODEL = None
NORM_MEAN = None
NORM_STD = None
MODEL_LOAD_ERROR = None
FFMPEG_STATUS = None


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def load_prediction_resources() -> None:
    global MODEL, NORM_MEAN, NORM_STD, MODEL_LOAD_ERROR, FFMPEG_STATUS

    try:
        MODEL = load_cnn_model(DEFAULT_MODEL_PATH)
        NORM_MEAN, NORM_STD = load_norm_stats(DEFAULT_NORM_PATH)
        MODEL_LOAD_ERROR = None
        logger.info("CNN model and normalization stats loaded successfully.")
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
    if MODEL_LOAD_ERROR is not None or MODEL is None or NORM_MEAN is None or NORM_STD is None:
        logger.error(f"Predict request rejected because model not loaded: {MODEL_LOAD_ERROR}")
        return error_response("The prediction model could not be loaded.", 503)

    if "audio" not in request.files:
        return error_response("No audio file was uploaded.")

    file = request.files["audio"]
    if not file or not file.filename:
        return error_response("No audio file was selected.")

    if not allowed_file(file.filename):
        return error_response("Unsupported file type. Please upload a WAV, MP3, M4A, WebM, or OGG file.")

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    original_name = secure_filename(file.filename) or "recording.wav"
    suffix = Path(original_name).suffix.lower()
    temp_input_path = UPLOAD_DIR / f"{uuid.uuid4().hex}{suffix}"
    temp_converted_wav = None
    source = request.form.get("source", "upload")

    try:
        file.save(temp_input_path)
        if temp_input_path.stat().st_size == 0:
            return error_response("The uploaded file is empty.")

        # Convert uploaded/recorded audio (M4A, MP3, WebM, OGG, or non-standard WAV)
        # to normalized 22050 Hz 16-bit mono WAV using FFmpeg
        temp_converted_wav = convert_audio_to_standard_wav(temp_input_path)

        # Validate audio content and duration
        _audio, _sample_rate, duration = load_and_validate_audio(temp_converted_wav, source=source)

        # Run CNN prediction on the standardized audio
        result = predict_with_model(temp_converted_wav, MODEL, NORM_MEAN, NORM_STD)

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
    except AudioValidationError as exc:
        logger.warning(f"Audio validation failed for '{original_name}': {exc}")
        return error_response(str(exc), 400)
    except AudioConversionError as exc:
        logger.error(f"Audio conversion failed for '{original_name}': {exc}", exc_info=True)
        return error_response("Unable to process this audio format. Please try WAV, MP3, or M4A.", 400)
    except Exception as exc:
        logger.error(f"Unexpected prediction exception for '{original_name}': {exc}", exc_info=True)
        return error_response("Unable to process this audio file. Please ensure the file is valid.", 500)
    finally:
        for p in (temp_input_path, temp_converted_wav):
            if p and p.exists():
                try:
                    p.unlink(missing_ok=True)
                except OSError as exc:
                    logger.debug(f"Failed to delete temp file {p}: {exc}")


@app.errorhandler(413)
def request_entity_too_large(_error):
    return error_response("File is too large. Please upload an audio file under 16 MB.", 413)


load_prediction_resources()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)

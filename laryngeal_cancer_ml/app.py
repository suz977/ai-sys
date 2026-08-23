from pathlib import Path
import os
import sys
import tempfile
import uuid

from flask import Flask, jsonify, render_template, request
import librosa
import numpy as np
import soundfile as sf
from werkzeug.utils import secure_filename

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR / "code"))

from predict_voice import (
    DEFAULT_MODEL_PATH,
    DEFAULT_NORM_PATH,
    load_cnn_model,
    load_norm_stats,
    predict_with_model,
)


UPLOAD_DIR = Path(os.environ.get("UPLOAD_FOLDER", tempfile.gettempdir())) / "laryngeal_uploads"
ALLOWED_EXTENSIONS = {"wav", "mp3", "m4a", "webm", "ogg"}
MAX_UPLOAD_SIZE = 16 * 1024 * 1024
MIN_RECORDING_SECONDS = 3.0
MAX_AUDIO_SECONDS = 32.0
MIN_SIGNAL_RMS = 1e-5

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_SIZE
app.config["UPLOAD_FOLDER"] = UPLOAD_DIR

MODEL = None
NORM_MEAN = None
NORM_STD = None
MODEL_LOAD_ERROR = None


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def load_prediction_resources() -> None:
    global MODEL, NORM_MEAN, NORM_STD, MODEL_LOAD_ERROR

    try:
        MODEL = load_cnn_model(DEFAULT_MODEL_PATH)
        NORM_MEAN, NORM_STD = load_norm_stats(DEFAULT_NORM_PATH)
        MODEL_LOAD_ERROR = None
    except Exception as exc:
        MODEL_LOAD_ERROR = exc


def error_response(message: str, status_code: int = 400):
    return jsonify({"success": False, "error": message}), status_code


def load_audio_for_validation(path: Path) -> tuple[np.ndarray, int, float]:
    try:
        audio, sample_rate = librosa.load(path, sr=None, mono=True)
    except Exception as exc:
        raise ValueError("Unable to process the audio file.") from exc

    if audio.size == 0:
        raise ValueError("The uploaded audio is empty.")

    duration = float(librosa.get_duration(y=audio, sr=sample_rate))
    return audio, sample_rate, duration


def validate_audio(path: Path, source: str) -> tuple[np.ndarray, int, float]:
    audio, sample_rate, duration = load_audio_for_validation(path)

    if source == "recording" and duration < MIN_RECORDING_SECONDS:
        raise ValueError("Recording is too short. Please record your voice for at least 3 seconds.")
    if duration > MAX_AUDIO_SECONDS:
        raise ValueError("Audio is too long. Please keep recordings under 30 seconds.")

    rms = float(np.sqrt(np.mean(np.square(audio)))) if audio.size else 0.0
    if rms < MIN_SIGNAL_RMS:
        raise ValueError("The audio signal is too quiet or empty. Please record again in a quiet environment.")

    return audio, sample_rate, duration


def prepare_audio_for_prediction(path: Path, source: str) -> tuple[Path, Path | None, float]:
    audio, sample_rate, duration = validate_audio(path, source)
    if path.suffix.lower() in {".webm", ".ogg"}:
        converted_path = UPLOAD_DIR / f"{path.stem}_converted.wav"
        sf.write(converted_path, audio, sample_rate)
        return converted_path, converted_path, duration

    return path, None, duration


@app.get("/health")
def health():
    return jsonify({"status": "healthy"}), 200


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/predict")
def predict():
    if MODEL_LOAD_ERROR is not None or MODEL is None or NORM_MEAN is None or NORM_STD is None:
        return error_response("The prediction model could not be loaded.", 503)

    if "audio" not in request.files:
        return error_response("No audio file was uploaded.")

    file = request.files["audio"]
    if not file or not file.filename:
        return error_response("No audio file was selected.")

    if not allowed_file(file.filename):
        return error_response("Unsupported file type. Please upload a WAV, MP3, M4A, WebM, or OGG file.")

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    original_name = secure_filename(file.filename)
    suffix = Path(original_name).suffix.lower()
    temp_path = UPLOAD_DIR / f"{uuid.uuid4().hex}{suffix}"
    converted_path = None
    source = request.form.get("source", "upload")

    try:
        file.save(temp_path)
        if temp_path.stat().st_size == 0:
            return error_response("The uploaded file is empty.")

        prediction_path, converted_path, duration = prepare_audio_for_prediction(temp_path, source)
        result = predict_with_model(prediction_path, MODEL, NORM_MEAN, NORM_STD)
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
    except ValueError as exc:
        return error_response(str(exc))
    except Exception:
        return error_response("Model prediction failed.", 500)
    finally:
        try:
            if converted_path and converted_path.exists():
                os.remove(converted_path)
            if temp_path.exists():
                os.remove(temp_path)
        except OSError:
            pass


@app.errorhandler(413)
def request_entity_too_large(_error):
    return error_response("File is too large. Please upload an audio file under 16 MB.", 413)


load_prediction_resources()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)

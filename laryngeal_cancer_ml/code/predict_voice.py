import argparse
from pathlib import Path
import sys

import librosa
import numpy as np
import tensorflow as tf


BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "voice_cnn_model_best.keras"
DEFAULT_NORM_PATH = BASE_DIR / "models" / "feature_norm_stats.npz"

LABELS = {
    0: "Normal",
    1: "Laryngocele",
    2: "Vox Senilis",
}


def extract_mfcc(path: str) -> np.ndarray:
    y_audio, sr = librosa.load(path, sr=22050)
    y_audio, _ = librosa.effects.trim(y_audio)

    mfcc = librosa.feature.mfcc(y=y_audio, sr=sr, n_mfcc=40).T

    max_len = 200
    if mfcc.shape[0] < max_len:
        pad_width = max_len - mfcc.shape[0]
        mfcc = np.pad(mfcc, ((0, pad_width), (0, 0)))
    else:
        mfcc = mfcc[:max_len]

    return mfcc.astype(np.float32)


def load_cnn_model(model_path: Path = DEFAULT_MODEL_PATH) -> tf.keras.Model:
    return tf.keras.models.load_model(model_path)


def load_norm_stats(norm_path: Path = DEFAULT_NORM_PATH) -> tuple[np.ndarray, np.ndarray]:
    stats = np.load(norm_path)
    return stats["mean"], stats["std"]


def preprocess_audio(path: str | Path, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    try:
        features = extract_mfcc(str(path))
        features = (features - mean.squeeze(axis=(0, 1))) / std.squeeze(axis=(0, 1))
        return np.expand_dims(features, axis=0)
    except Exception as exc:
        raise ValueError("Unable to process the audio file.") from exc


def predict_with_model(
    path: str | Path,
    model: tf.keras.Model,
    mean: np.ndarray,
    std: np.ndarray,
) -> dict:
    features = preprocess_audio(path, mean, std)
    probabilities = model.predict(features, verbose=0)[0]
    pred_idx = int(np.argmax(probabilities))
    probabilities_percent = {
        LABELS[idx]: float(probabilities[idx] * 100) for idx in range(len(LABELS))
    }

    return {
        "prediction": LABELS[pred_idx],
        "confidence": float(probabilities[pred_idx] * 100),
        "probabilities": probabilities_percent,
        "class_index": pred_idx,
    }


def predict_audio(
    path: str | Path,
    model_path: Path = DEFAULT_MODEL_PATH,
    norm_path: Path = DEFAULT_NORM_PATH,
) -> dict:
    model = load_cnn_model(model_path)
    mean, std = load_norm_stats(norm_path)
    return predict_with_model(path, model, mean, std)


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict voice class from an audio file.")
    parser.add_argument("audio", nargs="?", help="Path to input audio file")
    parser.add_argument(
        "--model",
        default=None,
        help="Path to trained model file (.keras or .h5)",
    )
    parser.add_argument(
        "--norm",
        default=None,
        help="Path to normalization stats npz file",
    )
    args = parser.parse_args()

    if args.model is None:
        args.model = DEFAULT_MODEL_PATH
    if args.norm is None:
        args.norm = DEFAULT_NORM_PATH

    if args.audio is None:
        print("Usage: python predict_voice.py <path_to_audio_file>")
        print("\nExample:")
        print("  python predict_voice.py dataset/patient-vocal-dataset/Normal/sample.wav")
        print("  python predict_voice.py dataset/patient-vocal-dataset/Laryngozele/patient1.wav")
        sys.exit(1)

    audio_path = Path(args.audio)
    model_path = Path(args.model)
    norm_path = Path(args.norm)

    if not audio_path.exists():
        print(f"Error: Audio file not found: {audio_path}")
        sys.exit(1)

    if not model_path.exists():
        print(f"Error: Model not found at '{model_path}'")
        print("Please run train_cnn.py first to train the model")
        sys.exit(1)

    if not norm_path.exists():
        print(f"Error: Normalization stats not found at '{norm_path}'")
        sys.exit(1)

    print(f"\nProcessing audio file: {audio_path.name}")

    try:
        features = extract_mfcc(str(audio_path))
    except Exception as exc:
        print(f"Error extracting features: {exc}")
        sys.exit(1)

    print(f"Features extracted: shape {features.shape}")

    print(f"Loading model from: {model_path}")
    try:
        model = load_cnn_model(model_path)
        mean, std = load_norm_stats(norm_path)
        result = predict_with_model(audio_path, model, mean, std)
    except Exception as exc:
        print(f"Error running prediction: {exc}")
        sys.exit(1)

    print("\nMaking prediction...")

    print("\n" + "=" * 60)
    print("PREDICTION RESULTS")
    print("=" * 60)
    print(f"Predicted Condition: {result['prediction']}")
    print(f"Confidence: {result['confidence']:.2f}%")
    print("\nAll Probabilities:")
    for label, prob in result["probabilities"].items():
        bar = "#" * int(prob / 5) + "." * (20 - int(prob / 5))
        print(f"  {label:15} | {bar} | {prob:6.2f}%")
    print("=" * 60)


if __name__ == "__main__":
    main()

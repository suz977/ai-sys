import logging
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import uuid

import librosa
import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)

MIN_RECORDING_SECONDS = 3.0
MAX_AUDIO_SECONDS = 32.0
MIN_SIGNAL_RMS = 1e-5
TARGET_SAMPLE_RATE = 22050
CONVERSION_TIMEOUT_SECONDS = 20

_CACHED_FFMPEG_EXE = None


class AudioProcessingError(Exception):
    """Base exception for audio processing errors."""
    pass


class AudioConversionError(AudioProcessingError):
    """Raised when FFmpeg conversion fails."""
    pass


class AudioConversionTimeoutError(AudioProcessingError):
    """Raised when FFmpeg conversion times out."""
    pass


class AudioValidationError(AudioProcessingError):
    """Raised when audio fails quality/duration validation checks."""
    pass


def get_ffmpeg_executable() -> str:
    """
    Locates and returns the path to the ffmpeg executable.
    Checks multiple resolution strategies:
    1. FFMPEG_BINARY / FFMPEG_PATH environment variables
    2. System PATH (shutil.which('ffmpeg'))
    3. imageio_ffmpeg package static binary
    4. Common project and Linux system directories
    """
    global _CACHED_FFMPEG_EXE
    if _CACHED_FFMPEG_EXE and (os.path.isfile(_CACHED_FFMPEG_EXE) or shutil.which(_CACHED_FFMPEG_EXE)):
        return _CACHED_FFMPEG_EXE

    # 1. Environment variables
    for env_var in ("FFMPEG_BINARY", "FFMPEG_PATH"):
        env_val = os.environ.get(env_var)
        if env_val and os.path.isfile(env_val):
            _CACHED_FFMPEG_EXE = env_val
            _ensure_in_path(_CACHED_FFMPEG_EXE)
            return _CACHED_FFMPEG_EXE

    # 2. System PATH
    system_ffmpeg = shutil.which("ffmpeg") or shutil.which("ffmpeg.exe")
    if system_ffmpeg:
        _CACHED_FFMPEG_EXE = system_ffmpeg
        return _CACHED_FFMPEG_EXE

    # 3. imageio_ffmpeg static binary
    try:
        import imageio_ffmpeg
        imageio_exe = imageio_ffmpeg.get_ffmpeg_exe()
        if imageio_exe and os.path.isfile(imageio_exe):
            _CACHED_FFMPEG_EXE = imageio_exe
            _ensure_in_path(_CACHED_FFMPEG_EXE)
            return _CACHED_FFMPEG_EXE
    except Exception as exc:
        logger.debug(f"imageio_ffmpeg lookup failed: {exc}")

    # 4. Project relative and standard system paths
    base_dir = Path(__file__).resolve().parent.parent
    candidate_paths = [
        base_dir / "bin" / "ffmpeg",
        base_dir / "bin" / "ffmpeg.exe",
        Path("/usr/bin/ffmpeg"),
        Path("/usr/local/bin/ffmpeg"),
        Path("/opt/ffmpeg/ffmpeg"),
    ]
    for cand in candidate_paths:
        if cand.is_file() and os.access(str(cand), os.X_OK):
            _CACHED_FFMPEG_EXE = str(cand)
            _ensure_in_path(_CACHED_FFMPEG_EXE)
            return _CACHED_FFMPEG_EXE

    raise RuntimeError(
        "FFmpeg executable not found. Please install FFmpeg or include imageio-ffmpeg in requirements.txt."
    )


def _ensure_in_path(executable_path: str) -> None:
    """Ensures the directory containing the FFmpeg binary is present in os.environ['PATH']."""
    try:
        bin_dir = os.path.dirname(os.path.abspath(executable_path))
        current_path = os.environ.get("PATH", "")
        if bin_dir not in current_path.split(os.pathsep):
            os.environ["PATH"] = bin_dir + os.pathsep + current_path
    except Exception as exc:
        logger.debug(f"Failed to append ffmpeg dir to PATH: {exc}")


def check_ffmpeg_version() -> str:
    """Executes ffmpeg -version to verify functionality and returns the first line."""
    exe = get_ffmpeg_executable()
    try:
        proc = subprocess.run(
            [exe, "-y", "-nostdin", "-hide_banner", "-version"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=10,
            check=True,
        )
        first_line = proc.stdout.strip().split("\n")[0] if proc.stdout else "FFmpeg version unknown"
        logger.info(f"FFmpeg verified: {exe} ({first_line})")
        return f"{exe}: {first_line}"
    except Exception as exc:
        logger.error(f"FFmpeg verification failed for {exe}: {exc}")
        raise RuntimeError(f"FFmpeg executable at {exe} failed verification: {exc}") from exc


def convert_audio_to_standard_wav(input_path: Path | str, output_path: Path | str | None = None) -> Path:
    """
    Converts any audio file (M4A, MP3, WebM, OGG, WAV, etc.) to a standardized:
    - WAV container
    - PCM 16-bit (pcm_s16le)
    - Mono (1 channel)
    - 22050 Hz sample rate
    """
    in_p = Path(input_path).resolve()
    if not in_p.exists():
        raise FileNotFoundError(f"Input audio file not found: {in_p}")

    if output_path is None:
        upload_dir = Path(os.environ.get("UPLOAD_FOLDER", tempfile.gettempdir())) / "laryngeal_uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        out_p = upload_dir / f"{uuid.uuid4().hex}_converted.wav"
    else:
        out_p = Path(output_path).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg_exe = get_ffmpeg_executable()
    logger.info("Stage (b): FFmpeg executable resolved: %s", ffmpeg_exe)

    cmd = [
        ffmpeg_exe,
        "-y",
        "-nostdin",
        "-hide_banner",
        "-loglevel", "error",
        "-i", str(in_p),
        "-vn",
        "-sn",
        "-dn",
        "-ac", "1",
        "-ar", str(TARGET_SAMPLE_RATE),
        "-c:a", "pcm_s16le",
        "-f", "wav",
        str(out_p),
    ]

    logger.info("Stage (c): FFmpeg conversion started: input=%s (%d bytes), output=%s", in_p.name, in_p.stat().st_size, out_p.name)
    t_start = time.perf_counter()

    try:
        proc = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=CONVERSION_TIMEOUT_SECONDS,
        )
        elapsed = time.perf_counter() - t_start

        if proc.returncode != 0:
            err_msg = proc.stderr.strip() or f"FFmpeg exited with code {proc.returncode}"
            logger.error("FFmpeg conversion failed for %s: %s", in_p.name, err_msg)
            if out_p.exists():
                try:
                    out_p.unlink(missing_ok=True)
                except OSError:
                    pass
            raise AudioConversionError(f"FFmpeg conversion failed: {err_msg}")

        if not out_p.exists() or out_p.stat().st_size == 0:
            if out_p.exists():
                try:
                    out_p.unlink(missing_ok=True)
                except OSError:
                    pass
            raise AudioConversionError("Converted WAV file is empty or missing.")

        out_size = out_p.stat().st_size
        logger.info(
            "Stage (d): FFmpeg conversion completed in %.3fs: output=%s, size=%d bytes",
            elapsed,
            out_p.name,
            out_size,
        )
        return out_p
    except subprocess.TimeoutExpired as exc:
        elapsed = time.perf_counter() - t_start
        logger.error(
            "FFmpeg conversion timed out after %.2fs (>%ds limit) for %s",
            elapsed,
            CONVERSION_TIMEOUT_SECONDS,
            in_p.name,
        )
        if out_p.exists():
            try:
                out_p.unlink(missing_ok=True)
            except OSError:
                pass
        raise AudioConversionTimeoutError("Audio conversion timed out. Please try another audio file.") from exc
    except (AudioConversionError, AudioConversionTimeoutError):
        raise
    except Exception as exc:
        logger.error("Unexpected error during audio conversion for %s: %s", in_p.name, exc, exc_info=True)
        if out_p.exists():
            try:
                out_p.unlink(missing_ok=True)
            except OSError:
                pass
        raise AudioConversionError(f"Audio conversion failed: {exc}") from exc


def load_and_validate_audio(wav_path: Path | str, source: str = "upload") -> tuple[np.ndarray, int, float]:
    """
    Loads a standardized WAV file and validates duration, non-emptiness, and RMS energy.
    Returns: (audio_signal, sample_rate, duration_seconds)
    """
    p = Path(wav_path)
    if not p.exists():
        raise FileNotFoundError(f"WAV file not found: {p}")

    logger.info("Stage (e): Converted WAV validation started: %s", p.name)

    try:
        audio, sample_rate = sf.read(str(p), dtype="float32")
    except Exception as exc:
        try:
            audio, sample_rate = librosa.load(str(p), sr=TARGET_SAMPLE_RATE, mono=True)
        except Exception as inner_exc:
            logger.error(f"Failed to load audio from {p}: {inner_exc}", exc_info=True)
            raise AudioValidationError("Unable to process the audio file.") from inner_exc

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    if audio.size == 0:
        raise AudioValidationError("The uploaded audio is empty.")

    duration = float(len(audio) / sample_rate)

    if source == "recording" and duration < MIN_RECORDING_SECONDS:
        raise AudioValidationError(
            f"Recording is too short ({duration:.1f}s). Please record your voice for at least 3 seconds."
        )
    if duration > MAX_AUDIO_SECONDS:
        raise AudioValidationError(
            f"Audio is too long ({duration:.1f}s). Please keep recordings under 30 seconds."
        )

    rms = float(np.sqrt(np.mean(np.square(audio)))) if audio.size else 0.0
    if rms < MIN_SIGNAL_RMS:
        raise AudioValidationError(
            "The audio signal is too quiet or empty. Please record again in a quiet environment."
        )

    logger.info(
        "Stage (f): Duration detection completed: duration=%.2fs, sample_rate=%d, rms=%.6f",
        duration,
        sample_rate,
        rms,
    )

    return audio, sample_rate, duration

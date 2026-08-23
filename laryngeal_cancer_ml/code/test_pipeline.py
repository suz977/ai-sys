import io
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import audio_utils
from app import UPLOAD_DIR, app


def run_tests():
    client = app.test_client()

    print("============================================================")
    print("RUNNING FLASK PREDICTION ENDPOINT TEST SUITE")
    print("============================================================")

    # 1. Health check
    res = client.get("/health")
    print(f"1. GET /health: Status {res.status_code}, Body: {res.get_json()}")
    assert res.status_code == 200

    # 2. Index page
    res = client.get("/")
    print(f"2. GET /: Status {res.status_code}, HTML length: {len(res.get_data(as_text=True))}")
    assert res.status_code == 200

    # Prepare test sample files
    test_dir = Path(__file__).resolve().parent.parent / "test_samples"
    test_dir.mkdir(exist_ok=True)
    src_wav = Path(__file__).resolve().parent.parent / "dataset" / "patient-vocal-dataset" / "Normal" / "11-a_n.wav"

    # Create long sample (>3s) for recording tests
    ffmpeg_exe = audio_utils.get_ffmpeg_executable()
    long_wav = test_dir / "long_sample.wav"
    subprocess.run(
        [ffmpeg_exe, "-y", "-stream_loop", "3", "-i", str(src_wav), str(long_wav)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    formats = ["wav", "mp3", "m4a", "webm", "ogg"]
    for ext in formats:
        out_f = test_dir / f"sample_normal.{ext}"
        subprocess.run(
            [ffmpeg_exe, "-y", "-i", str(long_wav), str(out_f)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    # 3-7. Upload tests
    for ext in formats:
        file_path = test_dir / f"sample_normal.{ext}"
        with open(file_path, "rb") as f:
            data = {"audio": (f, file_path.name), "source": "upload"}
            res = client.post("/predict", data=data, content_type="multipart/form-data")
        json_data = res.get_json()
        print(
            f"Upload test ({ext.upper()}): Status {res.status_code}, "
            f"Pred: {json_data.get('prediction')}, Conf: {json_data.get('confidence')}%, "
            f"Dur: {json_data.get('duration')}s"
        )
        assert res.status_code == 200
        assert json_data.get("success") is True
        assert json_data.get("prediction") == "Normal"

    # 8-10. Recording tests
    for ext in ["m4a", "webm", "ogg"]:
        file_path = test_dir / f"sample_normal.{ext}"
        with open(file_path, "rb") as f:
            data = {"audio": (f, f"recording.{ext}"), "source": "recording"}
            res = client.post("/predict", data=data, content_type="multipart/form-data")
        json_data = res.get_json()
        print(
            f"Recording test ({ext.upper()}): Status {res.status_code}, "
            f"Pred: {json_data.get('prediction')}, Conf: {json_data.get('confidence')}%, "
            f"Dur: {json_data.get('duration')}s"
        )
        assert res.status_code == 200
        assert json_data.get("success") is True

    # 11. Short recording (<3s) validation
    short_wav = test_dir / "short_test.m4a"
    subprocess.run(
        [ffmpeg_exe, "-y", "-i", str(src_wav), str(short_wav)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    with open(short_wav, "rb") as f:
        data = {"audio": (f, "recording.m4a"), "source": "recording"}
        res = client.post("/predict", data=data, content_type="multipart/form-data")
    json_data = res.get_json()
    print(f"Short recording validation: Status {res.status_code}, Error: {json_data.get('error')}")
    assert res.status_code == 400
    assert "too short" in json_data.get("error", "").lower()

    # 12. Invalid format test
    data = {"audio": (io.BytesIO(b"dummy content"), "bad_file.txt"), "source": "upload"}
    res = client.post("/predict", data=data, content_type="multipart/form-data")
    json_data = res.get_json()
    print(f"Invalid format test: Status {res.status_code}, Error: {json_data.get('error')}")
    assert res.status_code == 400
    assert "unsupported file type" in json_data.get("error", "").lower()

    # 13. Corrupted audio test
    data = {"audio": (io.BytesIO(b"not a valid audio stream"), "corrupted.m4a"), "source": "upload"}
    res = client.post("/predict", data=data, content_type="multipart/form-data")
    json_data = res.get_json()
    print(f"Corrupted audio test: Status {res.status_code}, Error: {json_data.get('error')}")
    assert res.status_code == 400
    assert "unable to process this audio format" in json_data.get("error", "").lower()

    # 14. Check upload dir is clean
    remaining_files = list(UPLOAD_DIR.glob("*")) if UPLOAD_DIR.exists() else []
    print(f"Remaining temp files in {UPLOAD_DIR}: {len(remaining_files)}")
    assert len(remaining_files) == 0

    print("============================================================")
    print("ALL TEST CASES PASSED SUCCESSFULLY!")
    print("============================================================")


if __name__ == "__main__":
    run_tests()

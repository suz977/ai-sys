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

    # 8. User specific file test: "10-second pep talk.mp3"
    pep_talk_mp3 = test_dir / "10-second pep talk.mp3"
    subprocess.run(
        [ffmpeg_exe, "-y", "-i", str(long_wav), str(pep_talk_mp3)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    with open(pep_talk_mp3, "rb") as f:
        data = {"audio": (f, "10-second pep talk.mp3"), "source": "upload"}
        res = client.post("/predict", data=data, content_type="multipart/form-data")
    json_data = res.get_json()
    print(
        f"Pep talk MP3 test: Status {res.status_code}, "
        f"Pred: {json_data.get('prediction')}, Conf: {json_data.get('confidence')}%, "
        f"Dur: {json_data.get('duration')}s"
    )
    assert res.status_code == 200
    assert json_data.get("success") is True

    # 9. Fallback key 'file' instead of 'audio'
    with open(pep_talk_mp3, "rb") as f:
        data = {"file": (f, "10-second pep talk.mp3"), "source": "upload"}
        res = client.post("/predict", data=data, content_type="multipart/form-data")
    json_data = res.get_json()
    print(f"Fallback key 'file' test: Status {res.status_code}, Pred: {json_data.get('prediction')}")
    assert res.status_code == 200
    assert json_data.get("success") is True

    # 10. Blob without extension with mimetype
    with open(pep_talk_mp3, "rb") as f:
        data = {"audio": (f, "blob", "audio/mpeg"), "source": "upload"}
        res = client.post("/predict", data=data, content_type="multipart/form-data")
    json_data = res.get_json()
    print(f"Blob with mimetype test: Status {res.status_code}, Pred: {json_data.get('prediction')}")
    assert res.status_code == 200
    assert json_data.get("success") is True

    # 11-13. Recording tests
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

    # 14. Short recording (<3s) validation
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

    # 15. Invalid format test
    data = {"audio": (io.BytesIO(b"dummy content"), "bad_file.txt"), "source": "upload"}
    res = client.post("/predict", data=data, content_type="multipart/form-data")
    json_data = res.get_json()
    print(f"Invalid format test: Status {res.status_code}, Error: {json_data.get('error')}")
    assert res.status_code == 400
    assert "unsupported file type" in json_data.get("error", "").lower()

    # 16. Corrupted audio test
    data = {"audio": (io.BytesIO(b"not a valid audio stream"), "corrupted.m4a"), "source": "upload"}
    res = client.post("/predict", data=data, content_type="multipart/form-data")
    json_data = res.get_json()
    print(f"Corrupted audio test: Status {res.status_code}, Error: {json_data.get('error')}")
    assert res.status_code == 400
    assert "unable to process this audio format" in json_data.get("error", "").lower()

    # 17. HTTP Exception JSON handler test (404 and 405)
    res_404 = client.get("/nonexistent-endpoint")
    print(f"404 JSON test: Status {res_404.status_code}, Content-Type: {res_404.content_type}, Body: {res_404.get_json()}")
    assert res_404.status_code == 404
    assert res_404.is_json
    assert res_404.get_json().get("success") is False

    res_405 = client.get("/predict")
    print(f"405 JSON test: Status {res_405.status_code}, Content-Type: {res_405.content_type}, Body: {res_405.get_json()}")
    assert res_405.status_code == 405
    assert res_405.is_json
    assert res_405.get_json().get("success") is False

    # 18. Specific WhatsApp MP3 test
    whatsapp_mp3_path = Path(r"C:\Users\suyas\Downloads\WhatsApp Ptt 2026-08-23 at 23.20.53.mp3")
    if whatsapp_mp3_path.exists():
        with open(whatsapp_mp3_path, "rb") as f:
            data = {"audio": (f, "WhatsApp Ptt 2026-08-23 at 23.20.53.mp3"), "source": "upload"}
            res = client.post("/predict", data=data, content_type="multipart/form-data")
        json_data = res.get_json()
        print(
            f"WhatsApp Ptt MP3 test: Status {res.status_code}, "
            f"Pred: {json_data.get('prediction')}, Conf: {json_data.get('confidence')}%, "
            f"Dur: {json_data.get('duration')}s"
        )
        assert res.status_code == 200
        assert json_data.get("success") is True
        assert json_data.get("prediction") == "Normal"

    # 19. Specific WhatsApp OGG test
    whatsapp_ogg_path = Path(r"C:\Users\suyas\Downloads\WhatsApp Ptt 2026-08-23 at 23.20.53.ogg")
    if whatsapp_ogg_path.exists():
        with open(whatsapp_ogg_path, "rb") as f:
            data = {"audio": (f, "WhatsApp Ptt 2026-08-23 at 23.20.53.ogg"), "source": "upload"}
            res = client.post("/predict", data=data, content_type="multipart/form-data")
        json_data = res.get_json()
        print(
            f"WhatsApp Ptt OGG test: Status {res.status_code}, "
            f"Pred: {json_data.get('prediction')}, Conf: {json_data.get('confidence')}%, "
            f"Dur: {json_data.get('duration')}s"
        )
        assert res.status_code == 200
        assert json_data.get("success") is True
        assert json_data.get("prediction") == "Normal"

    # 20. Hard timeout simulation test
    import unittest.mock as mock
    with mock.patch("subprocess.run", side_effect=subprocess.TimeoutExpired(cmd=["ffmpeg"], timeout=20)):
        with open(pep_talk_mp3, "rb") as f:
            data = {"audio": (f, "timeout_test.mp3"), "source": "upload"}
            res = client.post("/predict", data=data, content_type="multipart/form-data")
        json_data = res.get_json()
        print(f"Timeout simulation test: Status {res.status_code}, Response: {json_data}")
        assert res.status_code == 400
        assert json_data.get("success") is False
        assert json_data.get("error") == "Audio conversion timed out. Please try another audio file."

    # 21. Check upload dir is clean
    remaining_files = list(UPLOAD_DIR.glob("*")) if UPLOAD_DIR.exists() else []
    print(f"Remaining temp files in {UPLOAD_DIR}: {len(remaining_files)}")
    assert len(remaining_files) == 0

    print("============================================================")
    print("ALL TEST CASES PASSED SUCCESSFULLY!")
    print("============================================================")


if __name__ == "__main__":
    run_tests()

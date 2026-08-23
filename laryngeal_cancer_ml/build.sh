#!/usr/bin/env bash
# Render Build Script for Laryngeal Cancer Voice ML Service
set -o errexit

echo "========================================="
echo "Starting Render Build Process"
echo "========================================="

echo "[1/3] Upgrading pip and installing Python dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

echo "[2/3] Verifying and configuring FFmpeg executable..."
python -c "import sys; sys.path.insert(0, 'code'); import audio_utils; print('Verified FFmpeg:', audio_utils.check_ffmpeg_version())" || {
  echo "Static-ffmpeg check failed. Downloading static Linux FFmpeg binary..."
  mkdir -p bin
  curl -L https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linux64-gpl.tar.xz -o ffmpeg.tar.xz
  tar -xf ffmpeg.tar.xz --strip-components=1 -C bin/ || tar -xf ffmpeg.tar.xz -C bin/
  chmod +x bin/ffmpeg bin/ffprobe || true
  rm -f ffmpeg.tar.xz
  export PATH="$(pwd)/bin:$PATH"
  ./bin/ffmpeg -version
}

echo "[3/3] Build completed successfully."
echo "========================================="

import librosa
import numpy as np
import soundfile as sf
import os
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent
INPUT_PATH = BASE_DIR / "dataset" / "patient-vocal-dataset" / "Laryngozele"
OUTPUT_PATH = BASE_DIR / "dataset" / "patient-vocal-dataset" / "augmented_Laryngozele"

os.makedirs(OUTPUT_PATH, exist_ok=True)

def augment_audio(input_file, output_prefix):
    y, sr = librosa.load(input_file, sr=22050)

    # 1. Pitch shift (correct API)
    y_pitch = librosa.effects.pitch_shift(y=y, sr=sr, n_steps=2)
    sf.write(OUTPUT_PATH / f"{output_prefix}_pitch.wav", y_pitch, sr)

    # 2. Time stretch (correct API)
    y_stretch = librosa.effects.time_stretch(y, rate=1.1)
    sf.write(OUTPUT_PATH / f"{output_prefix}_stretch.wav", y_stretch, sr)

    # 3. Add noise
    noise = np.random.randn(len(y)) * 0.005
    y_noise = y + noise
    sf.write(OUTPUT_PATH / f"{output_prefix}_noise.wav", y_noise, sr)

    # 4. Volume increase
    y_vol = y * 1.3
    sf.write(OUTPUT_PATH / f"{output_prefix}_vol.wav", y_vol, sr)


# Process all Laryngozele audio files
for file in os.listdir(INPUT_PATH):
    if file.endswith(".wav"):
        input_file = os.path.join(INPUT_PATH, file)
        prefix = file.split(".")[0]
        augment_audio(input_file, prefix)

print("Augmentation completed!")

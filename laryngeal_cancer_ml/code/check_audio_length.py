import librosa
import os
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent
path = BASE_DIR / "dataset" / "patient-vocal-dataset" / "Normal"

lengths = []

for f in os.listdir(path):
    if f.endswith(".wav"):
        y, sr = librosa.load(os.path.join(path, f), sr=22050)
        lengths.append(len(y) / sr)

print("Min length:", min(lengths))
print("Max length:", max(lengths))
print("Avg length:", sum(lengths)/len(lengths))

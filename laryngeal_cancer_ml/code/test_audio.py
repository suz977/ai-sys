import librosa
import matplotlib.pyplot as plt
import os
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent
audio_path = BASE_DIR / "dataset" / "patient-vocal-dataset" / "Normal"

# pick first audio file
first_file = os.listdir(audio_path)[0]
file_path = audio_path / first_file

y, sr = librosa.load(file_path, sr=22050)

plt.plot(y)
plt.title("Waveform")
plt.show()

print("Loaded:", file_path)

import librosa
import numpy as np
import os
from pathlib import Path

# Get the parent directory of the script
BASE_DIR = Path(__file__).parent.parent

DATASET_PATH = BASE_DIR / "dataset" / "patient-vocal-dataset"

# Include augmented files
FOLDERS = ["Normal", "Vox senilis", "Laryngozele", "augmented_Laryngozele"]

X = []
y = []

def extract_mfcc(path):
    y_audio, sr = librosa.load(path, sr=22050)
    y_audio, _ = librosa.effects.trim(y_audio)

    mfcc = librosa.feature.mfcc(y=y_audio, sr=sr, n_mfcc=40)
    mfcc = mfcc.T

    max_len = 200
    if mfcc.shape[0] < max_len:
        pad_width = max_len - mfcc.shape[0]
        mfcc = np.pad(mfcc, ((0, pad_width), (0, 0)))
    else:
        mfcc = mfcc[:max_len]

    return mfcc


for folder in FOLDERS:
    full_path = os.path.join(DATASET_PATH, folder)
    print("Processing:", full_path)

    for file in os.listdir(full_path):
        if file.endswith(".wav"):
            audio_path = os.path.join(full_path, file)

            features = extract_mfcc(audio_path)

            # Label mapping
            if folder == "Normal":
                label = 0
            elif folder == "Laryngozele":
                label = 1
            elif folder == "augmented_Laryngozele":
                label = 1      # SAME label as original Laryngozele
            elif folder == "Vox senilis":
                label = 2

            X.append(features)
            y.append(label)


X = np.array(X)
y = np.array(y)

np.save(BASE_DIR / "X_aug.npy", X)
np.save(BASE_DIR / "y_aug.npy", y)

print("Feature extraction completed!")
print("X shape:", X.shape)
print("y shape:", y.shape)

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import os
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent
AUDIO_PATH = BASE_DIR / "dataset" / "patient-vocal-dataset"
OUTPUT_PATH = BASE_DIR / "dataset" / "spectrograms"

classes = ["Normal", "Laryngozele", "Vox senilis", "augmented_Laryngozele"]

os.makedirs(OUTPUT_PATH, exist_ok=True)

for cls in classes:
    cls_in = os.path.join(AUDIO_PATH, cls)
    
    # Use same label for augmented Laryngozele
    cls_out = "Laryngozele" if cls == "augmented_Laryngozele" else cls
    
    out_dir = os.path.join(OUTPUT_PATH, cls_out)
    os.makedirs(out_dir, exist_ok=True)

    for file in os.listdir(cls_in):
        if file.endswith(".wav"):
            file_path = os.path.join(cls_in, file)
            y, sr = librosa.load(file_path, sr=22050)
            
            # Create mel spectrogram
            S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
            S_DB = librosa.power_to_db(S, ref=np.max)
            
            # Save image
            save_path = os.path.join(out_dir, file.replace(".wav", ".png"))
            
            plt.figure(figsize=(2,2))
            plt.axis("off")
            librosa.display.specshow(S_DB, sr=sr, cmap="magma")
            plt.savefig(save_path, bbox_inches='tight', pad_inches=0)
            plt.close()

print("Spectrogram generation completed!")

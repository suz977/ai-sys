import numpy as np
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent
y = np.load(BASE_DIR / "y.npy")

print("Class counts:", Counter(y))

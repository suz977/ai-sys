import random
import numpy as np
import tensorflow as tf
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import Sequential
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.layers import Conv1D, MaxPooling1D, BatchNormalization, GlobalAveragePooling1D, Dense, Dropout, SpatialDropout1D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2

SEED = 42
np.random.seed(SEED)
random.seed(SEED)
tf.random.set_seed(SEED)

# Get the parent directory of the script
BASE_DIR = Path(__file__).parent.parent

# Load features
X = np.load(BASE_DIR / "X_aug.npy")
y = np.load(BASE_DIR / "y_aug.npy")

print("Loaded dataset:", X.shape, y.shape)

# Keep test split directly comparable to your previous setup: 80% train, 20% test
X_train_all, X_test, y_train_all, y_test = train_test_split(
    X, y, test_size=0.20, random_state=SEED, stratify=y
)

# Create explicit validation split from training pool (80/20 of train pool)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_all, y_train_all, test_size=0.20, random_state=SEED, stratify=y_train_all
)

# Normalize using train statistics only
mean = X_train.mean(axis=(0, 1), keepdims=True)
std = X_train.std(axis=(0, 1), keepdims=True) + 1e-6

X_train = (X_train - mean) / std
X_val = (X_val - mean) / std
X_test = (X_test - mean) / std

print("Train/Val/Test:", X_train.shape, X_val.shape, X_test.shape)

# Save normalization artifacts for inference on new voice samples
models_dir = BASE_DIR / "models"
models_dir.mkdir(parents=True, exist_ok=True)
norm_stats_path = models_dir / "feature_norm_stats.npz"
np.savez(norm_stats_path, mean=mean.astype(np.float32), std=std.astype(np.float32))
print(f"Saved normalization stats: {norm_stats_path}")

# Balanced class weights
classes = np.unique(y_train)
weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
class_weights = {int(c): float(w) for c, w in zip(classes, weights)}
print("CLASS WEIGHTS:", class_weights)

# CNN model
model = Sequential([
    Conv1D(64, 5, padding="same", activation="relu", input_shape=(200, 40)),
    BatchNormalization(),
    MaxPooling1D(2),
    SpatialDropout1D(0.20),

    Conv1D(128, 5, padding="same", activation="relu"),
    BatchNormalization(),
    MaxPooling1D(2),
    SpatialDropout1D(0.25),

    Conv1D(256, 3, padding="same", activation="relu"),
    BatchNormalization(),
    MaxPooling1D(2),
    SpatialDropout1D(0.30),

    GlobalAveragePooling1D(),
    Dense(128, activation="relu", kernel_regularizer=l2(1e-4)),
    Dropout(0.50),
    Dense(3, activation="softmax"),
])

model.compile(
    optimizer=Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

model.summary()

callbacks = [
    EarlyStopping(monitor="val_accuracy", mode="max", patience=12, restore_best_weights=True),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6, verbose=1),
    ModelCheckpoint(
        models_dir / "voice_cnn_model_best.keras",
        monitor="val_accuracy",
        mode="max",
        save_best_only=True,
        verbose=1,
    ),
]

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=80,
    batch_size=32,
    callbacks=callbacks,
    class_weight=class_weights,
    verbose=1,
)

val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)

print("VAL ACCURACY:", val_acc)
print("TEST ACCURACY:", test_acc)

# Save final model
model.save(models_dir / "voice_cnn_model.h5")
print("Model saved!")
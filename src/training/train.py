"""Training entry points; run on Kaggle with a validated split manifest."""

import argparse
import json
from pathlib import Path

import pandas as pd
import tensorflow as tf

from src.data.pipeline import make_dataset
from src.models.cnn import build_baseline
from src.models.transfer import build_efficientnet
from src.utils.config import CLASS_NAMES, IMAGE_SIZE, SEED


# Train the chosen model and save the best one
def train(model_name, split_csv, output_dir, epochs=30, batch_size=32):
    tf.keras.utils.set_random_seed(SEED)
    frame = pd.read_csv(split_csv)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_ds = make_dataset(frame[frame.split == "train"], True, batch_size)
    val_ds = make_dataset(frame[frame.split == "validation"], False, batch_size)
    backbone = None
    if model_name == "baseline":
        model = build_baseline((*IMAGE_SIZE, 3), len(CLASS_NAMES))
    else:
        model, backbone = build_efficientnet((*IMAGE_SIZE, 3), len(CLASS_NAMES))
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        output_dir / f"{model_name}.keras", monitor="val_loss", save_best_only=True
    )

    # Stop early and lower the learning rate when stuck
    def make_callbacks(history_name):
        return [
            checkpoint,
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=5, restore_best_weights=True
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.2, patience=2, min_lr=1e-7
            ),
            tf.keras.callbacks.CSVLogger(output_dir / history_name),
        ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=make_callbacks(f"{model_name}_history.csv"),
    )
    # Fine-tune the last 30 layers
    if backbone is not None:
        backbone.trainable = True
        for layer in backbone.layers[:-30]:
            layer.trainable = False
        for layer in backbone.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False
        model.compile(
            optimizer=tf.keras.optimizers.Adam(1e-5),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=min(epochs, 10),
            callbacks=make_callbacks(f"{model_name}_finetune_history.csv"),
        )
    config = {
        "model": model_name,
        "class_names": CLASS_NAMES,
        "image_size": IMAGE_SIZE,
        "input_scale": "0..255",
        "seed": SEED,
        "split_csv": str(split_csv),
        "tensorflow": tf.__version__,
        "weights": "imagenet" if model_name == "efficientnet" else None,
    }
    (output_dir / f"{model_name}_config.json").write_text(json.dumps(config, indent=2))
    (output_dir / "class_mapping.json").write_text(
        json.dumps({n: i for i, n in enumerate(CLASS_NAMES)}, indent=2)
    )
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["baseline", "efficientnet"])
    parser.add_argument("split_csv", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("model_artifacts/models"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    train(args.model, args.split_csv, args.output_dir, args.epochs, args.batch_size)

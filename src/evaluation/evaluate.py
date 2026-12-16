"""Final one-time test evaluation for an already selected model."""

import argparse
import json
from pathlib import Path

import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from src.data.pipeline import make_dataset
from src.utils.config import CLASS_NAMES


# Final check on the test set
def evaluate(model_path, split_csv, output_dir):
    frame = pd.read_csv(split_csv)
    test = frame[frame.split == "test"]
    if test.empty:
        raise ValueError("No test rows found.")
    model = tf.keras.models.load_model(model_path)
    y_true = test.label.map({name: i for i, name in enumerate(CLASS_NAMES)}).to_numpy()
    probabilities = model.predict(make_dataset(test, False), verbose=0)
    if probabilities.shape != (len(test), len(CLASS_NAMES)):
        raise ValueError(f"Unexpected output shape: {probabilities.shape}")
    y_pred = probabilities.argmax(axis=1)
    # Precision, recall and F1 for each class
    report = classification_report(
        y_true, y_pred, labels=range(4), target_names=CLASS_NAMES, output_dict=True, zero_division=0
    )
    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=range(4)).tolist(),
        "note": "Metrics are model outputs on this dataset, not clinical performance.",
    }
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "test_evaluation.json").write_text(json.dumps(result, indent=2))
    pd.DataFrame(
        {
            "path": test.path,
            "true": y_true,
            "predicted": y_pred,
            "max_score": probabilities.max(axis=1),
        }
    ).to_csv(out / "test_predictions.csv", index=False)
    print(
        json.dumps(
            {"accuracy": result["accuracy"], "confusion_matrix": result["confusion_matrix"]},
            indent=2,
        )
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("split_csv", type=Path)
    p.add_argument("--output-dir", type=Path, default=Path("experiments/final"))
    a = p.parse_args()
    evaluate(a.model, a.split_csv, a.output_dir)

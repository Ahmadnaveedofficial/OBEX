"""Create deterministic stratified splits with exact-duplicate hashes kept together."""

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils.config import CLASS_NAMES, SEED


# Split into train, validation and test
def make_splits(audit: dict, seed: int = SEED) -> pd.DataFrame:
    df = pd.DataFrame(audit["records"])
    # Skip duplicates with conflicting labels
    # Drop images that appear under two different labels
    label_counts = df.groupby("sha256")["label"].nunique()
    conflicts = set(label_counts[label_counts > 1].index)
    df = df[~df.sha256.isin(conflicts)].drop_duplicates("sha256").copy()
    if df.empty or set(df.label) != set(CLASS_NAMES):
        raise ValueError("All four classes need at least one unambiguous unique image.")
    train_val, test = train_test_split(df, test_size=0.15, random_state=seed, stratify=df.label)
    train, val = train_test_split(
        train_val, test_size=(0.15 / 0.85), random_state=seed, stratify=train_val.label
    )
    for part, name in ((train, "train"), (val, "validation"), (test, "test")):
        part.loc[:, "split"] = name
    result = (
        pd.concat([train, val, test]).sort_values(["split", "label", "path"]).reset_index(drop=True)
    )
    assert result.groupby("sha256").split.nunique().max() == 1
    return result


# Run the split from the terminal
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audit_json", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/processed/splits.csv"))
    args = parser.parse_args()
    audit = json.loads(args.audit_json.read_text(encoding="utf-8"))
    split = make_splits(audit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    split.to_csv(args.output, index=False)
    print(split.groupby(["split", "label"]).size().unstack(fill_value=0).to_string())
    print(f"Unique images: {len(split)}. Patient-level split is not claimed.")


if __name__ == "__main__":
    main()

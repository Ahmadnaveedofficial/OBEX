"""Dataset file inventory, image integrity and byte-identical duplicate audit."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from PIL import Image

from src.utils.config import FOLDER_TO_CLASS, SUPPORTED_EXTENSIONS


# Check every image and find exact duplicates
def audit_dataset(root: Path) -> dict:
    root = Path(root)
    records, exclusions, hashes = [], [], defaultdict(list)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")
    files = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    for path in files:
        label_folder = path.parent.name.lower()
        label = FOLDER_TO_CLASS.get(label_folder)
        if not label:
            exclusions.append({"path": str(path), "reason": "unrecognized_class_folder"})
            continue
        try:
            # Same hash means the files are identical
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                width, height = image.size
                mode, fmt = image.mode, image.format
            rec = {
                "path": str(path.resolve()),
                "label": label,
                "sha256": digest,
                "width": width,
                "height": height,
                "mode": mode,
                "format": fmt,
            }
            records.append(rec)
            hashes[digest].append(rec["path"])
        except Exception as exc:
            exclusions.append(
                {"path": str(path), "reason": f"unreadable: {type(exc).__name__}: {exc}"}
            )
    duplicate_groups = [paths for paths in hashes.values() if len(paths) > 1]
    duplicate_paths = {p for group in duplicate_groups for p in group}
    class_counts = {
        name: sum(r["label"] == name for r in records) for name in FOLDER_TO_CLASS.values()
    }
    unique_class_counts = {
        name: len({r["sha256"] for r in records if r["label"] == name})
        for name in FOLDER_TO_CLASS.values()
    }
    return {
        "dataset_root": str(root.resolve()),
        "total_supported_files": len(files),
        "recognized_labeled_files": len(records),
        "readable_images": len(records),
        "unique_images_by_sha256": len(hashes),
        "duplicate_groups": len(duplicate_groups),
        "duplicate_extra_copies": sum(len(g) - 1 for g in duplicate_groups),
        "files_participating_in_duplicate_groups": len(duplicate_paths),
        "class_file_counts": class_counts,
        "class_unique_hash_counts": unique_class_counts,
        "dimensions": {
            f"{w}x{h}": sum(r["width"] == w and r["height"] == h for r in records)
            for w, h in sorted({(r["width"], r["height"]) for r in records})
        },
        "color_modes": {
            m: sum(r["mode"] == m for r in records) for m in sorted({r["mode"] for r in records})
        },
        "records": records,
        "exclusions": exclusions,
        "limitations": [
            "SHA-256 detects exact byte duplicates only; near-duplicates need separate review.",
            "Patient identifiers and provenance are not inferred from folder names.",
        ],
    }


# Run the audit from the terminal
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/processed/dataset_audit.json"))
    args = parser.parse_args()
    result = audit_dataset(args.dataset_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    summary = {k: v for k, v in result.items() if k not in {"records", "exclusions"}}
    print(json.dumps(summary, indent=2))
    print(f"Audit saved to {args.output}; excluded files: {len(result['exclusions'])}")


if __name__ == "__main__":
    main()

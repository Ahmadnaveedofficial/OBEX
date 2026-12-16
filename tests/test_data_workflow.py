"""Small deterministic checks for audit and duplicate-safe split logic."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.data.audit import audit_dataset

if importlib.util.find_spec("pandas"):
    from src.data.split import make_splits
else:
    make_splits = None


# Checks for the audit and the split
class DataWorkflowTests(unittest.TestCase):
    def test_audit_counts_and_duplicate_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folders = ["glioma_tumor", "meningioma_tumor", "pituitary_tumor", "no_tumor"]
            for index, folder in enumerate(folders):
                (root / folder).mkdir()
                Image.new("RGB", (12, 10), (index * 40, 20, 30)).save(root / folder / "one.png")
            # Same image bytes copied under a second filename.
            (root / folders[0] / "copy.png").write_bytes(
                (root / folders[0] / "one.png").read_bytes()
            )
            result = audit_dataset(root)
            self.assertEqual(result["readable_images"], 5)
            self.assertEqual(result["unique_images_by_sha256"], 4)
            self.assertEqual(result["duplicate_extra_copies"], 1)

    @unittest.skipUnless(make_splits, "pandas is required for the split pipeline")
    def test_duplicate_hashes_do_not_cross_splits(self):
        rows = []
        classes = ["Glioma", "Meningioma", "Pituitary Tumor", "No Tumor"]
        for label in classes:
            for i in range(20):
                rows.append({"path": f"/{label}/{i}.jpg", "label": label, "sha256": f"{label}-{i}"})
        # Additional exact copy should collapse to the same unique image.
        rows.append({"path": "/duplicate.jpg", "label": "Glioma", "sha256": "Glioma-0"})
        result = make_splits({"records": rows})
        self.assertEqual(result.sha256.nunique(), 80)
        self.assertEqual(result.groupby("sha256").split.nunique().max(), 1)
        proportions = result.split.value_counts(normalize=True)
        self.assertAlmostEqual(proportions["test"], 0.15, delta=0.03)
        self.assertAlmostEqual(proportions["validation"], 0.15, delta=0.03)


if __name__ == "__main__":
    unittest.main()

"""Invalid-file and saved-history checks. Needs only Pillow (no TensorFlow/Streamlit)."""

import ast
import json
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from PIL import Image

from src.data.audit import audit_dataset

APP = Path(__file__).resolve().parents[1] / "streamlit_app" / "components" / "storage.py"
NAMES = {"load_app_state", "save_app_state", "save_history_image", "load_history_image"}


# Load only the storage functions, without Streamlit
def load_history_functions(root):
    """Run only the history functions from storage.py, pointed at a temporary folder."""
    tree = ast.parse(APP.read_text(encoding="utf-8"))
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in NAMES]
    env = {
        "json": json,
        "re": re,
        "Image": Image,
        "Path": Path,
        "st": MagicMock(),
        "ROOT": root,
        "STATE_PATH": root / "data" / "app_state.json",
        "HISTORY_IMAGES_DIR": root / "data" / "app_history_images",
        "MAX_HISTORY_RECORDS": 100,
    }
    exec(compile(tree, str(APP), "exec"), env)
    return SimpleNamespace(**{k: env[k] for k in NAMES | {"st", "STATE_PATH"}})


# Saving and loading history
class HistoryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.app = load_history_functions(self.root)

    def test_state_round_trip_and_record_limit(self):
        self.app.st.session_state.history = [{"index": i} for i in range(120)]
        self.app.st.session_state.last_result = {"index": 0}
        self.app.save_app_state()
        state = self.app.load_app_state()
        self.assertEqual(len(state["history"]), 100)
        self.assertEqual(state["last_result"], {"index": 0})

    def test_damaged_state_file_does_not_crash(self):
        self.app.load_app_state()
        for bad in ("{not json", "[]"):
            self.app.STATE_PATH.write_text(bad)
            self.assertEqual(self.app.load_app_state(), {"history": [], "last_result": None})

    def test_history_image_round_trip(self):
        path = self.app.save_history_image(Image.new("RGB", (8, 6)), "scan 1.png")
        self.assertEqual(self.app.load_history_image(path).size, (8, 6))

    def test_missing_corrupt_or_outside_images_return_none(self):
        (self.root / "bad.png").write_bytes(b"not an image")
        with tempfile.NamedTemporaryFile(suffix=".png") as outside:
            for path in (None, "missing.png", "bad.png", outside.name):
                self.assertIsNone(self.app.load_history_image(path))


# Broken files should be skipped
class InvalidFileTests(unittest.TestCase):
    def test_audit_excludes_corrupt_and_ignores_unsupported_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "no_tumor"
            folder.mkdir()
            (folder / "broken.jpg").write_bytes(b"not an image")
            (folder / "empty.png").write_bytes(b"")
            (folder / "notes.txt").write_text("text")
            result = audit_dataset(Path(tmp))
            self.assertEqual(result["readable_images"], 0)
            self.assertEqual(len(result["exclusions"]), 2)


if __name__ == "__main__":
    unittest.main()

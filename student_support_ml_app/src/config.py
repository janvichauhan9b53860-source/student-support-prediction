"""Project-wide configuration and column conventions."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
ID_HINTS = ("student_id", "studentid", "id", "roll_no", "rollno")
TARGET_HINTS = ("needs_support", "target", "label", "class")
POSITIVE_VALUES = {"yes", "y", "1", "true", "support", "needs support"}
NEGATIVE_VALUES = {"no", "n", "0", "false", "no support"}

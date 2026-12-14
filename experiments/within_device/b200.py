"""Reproduce B200 calibration or validation from the retained measurements."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
FIXED = ROOT / "datasets/raw/b200/fixed_grouped"
PRODUCTION = ROOT / "datasets/raw/b200/production"
CALIBRATION = PRODUCTION / "calibration"
VALIDATION = PRODUCTION / "validation"
def archive_measurement_paths():
    archive = VALIDATION / "archive"
    rechecks = VALIDATION / "rechecks"
    return (sorted(archive.glob("archive_*.jsonl.gz")) + sorted(archive.glob("nvfp4/archive_*.jsonl.gz")),
            sorted(rechecks.glob("recheck_*.jsonl")) + sorted(rechecks.glob("nvfp4/recheck_*.jsonl")))

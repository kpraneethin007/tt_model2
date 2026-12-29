"""Central deployment limits and paths. Keep API and worker settings aligned."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "app" / "static"
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)
VENDOR = ROOT / "vendor" / "ttanalytics" / "src"
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))
VERSION = "0.4.9"
MAX_ANALYSIS_SECONDS = 3600
MAX_UPLOAD_BYTES = 100 * 1024 * 1024
DEFAULT_ANALYSIS_SECONDS = 10

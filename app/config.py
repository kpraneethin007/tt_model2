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
VERSION = "0.6.0"
MAX_ANALYSIS_SECONDS = 60 * 60
MAX_UPLOAD_BYTES = 4 * 1024**3
UPLOAD_ERROR = "Maximum upload 4 GiB"

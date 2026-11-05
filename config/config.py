import os
from pathlib import Path

# Root directory of SomaT_ML
BASE_DIR = Path(__file__).resolve().parent.parent

# Assets and manifest directory (TomatoDiseasePipeline package_dir)
PACKAGE_DIR = BASE_DIR
ASSETS_DIR = BASE_DIR / "assets"
MANIFEST_PATH = BASE_DIR / "runtime_manifest.json"

# Server configuration
HOST = os.getenv("ML_HOST", "0.0.0.0")
PORT = int(os.getenv("ML_PORT", "8001"))
DEVICE = os.getenv("ML_DEVICE", "cpu")  # default CPU for laptop Core i3
VERIFY_ASSETS = os.getenv("VERIFY_ASSETS", "True").lower() == "true"

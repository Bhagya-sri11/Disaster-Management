from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
OUTPUT_DIR = DATA_DIR / "outputs"
DB_PATH = DATA_DIR / "sitescan.db"
MODELS_DIR = BASE_DIR / "models"
SAMPLES_DIR = BASE_DIR / "static" / "samples"
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"

for _d in (DATA_DIR, UPLOAD_DIR, OUTPUT_DIR, MODELS_DIR, SAMPLES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

DAMAGE_CLASSES = [
    "No Damage",
    "Minor Damage",
    "Major Damage",
    "Destroyed",
]

DAMAGE_COLORS = {
    "No Damage": "#16a34a",      # Green
    "Minor Damage": "#eab308",   # Amber/Yellow
    "Major Damage": "#f97316",   # Orange
    "Destroyed": "#dc2626",      # Red
}

# BGR colors for OpenCV image annotations
DAMAGE_BGR = {
    "No Damage": (74, 163, 22),
    "Minor Damage": (8, 179, 234),
    "Major Damage": (22, 115, 249),
    "Destroyed": (38, 38, 220),
}

PRIORITY_WEIGHTS = {
    "No Damage": 0.0,
    "Minor Damage": 25.0,
    "Major Damage": 70.0,
    "Destroyed": 100.0,
}

# Optional trained ONNX model path (e.g., xBD-trained ResNet/UNet classifier)
DEFAULT_ONNX_MODEL_PATH = MODELS_DIR / "sitescan_damage_classifier.onnx"

# Default geo-reference bounds (used when uploaded imagery has no EXIF/GeoTIFF metadata)
DEFAULT_AOI_CENTER = (37.7749, -122.4194)
DEFAULT_PIXEL_DEG_LAT = 0.0000045  # ~0.5m per pixel at mid-latitudes
DEFAULT_PIXEL_DEG_LON = 0.0000055

MAX_IMAGE_DIM = 1400
ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}

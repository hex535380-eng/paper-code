from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
RESULTS_DIR = BASE_DIR / "results"
MAX_CONTENT_LENGTH = 200 * 1024 * 1024
SECRET_KEY = "change-this-secret-key"

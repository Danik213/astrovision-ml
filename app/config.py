from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "astrovision.db"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "monitoring" / "reports"
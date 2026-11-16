import os
import re
import json
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Database: Uses PostgreSQL if DATABASE_URL is set in environment (e.g. Render/Supabase),
# otherwise defaults to local SQLite file for seamless local testing without Postgres setup.
_raw_db = os.getenv("DATABASE_URL")
if not _raw_db:
    _raw_db = f"sqlite:///{os.path.join(BASE_DIR, 'parkinson.db')}"
elif _raw_db.startswith("postgres://"):
    _raw_db = _raw_db.replace("postgres://", "postgresql+psycopg2://", 1)
elif _raw_db.startswith("postgresql://"):
    _raw_db = _raw_db.replace("postgresql://", "postgresql+psycopg2://", 1)
DATABASE_URL = _raw_db

# Audio is only used as a temporary file and deleted right after processing
AUDIO_STORAGE_DIR = os.getenv("AUDIO_STORAGE_DIR", os.path.join(BASE_DIR, "audio_storage"))

# Folder that CONTAINS the english_model and telugu_models folders
MODEL_ROOT = os.getenv("MODEL_ROOT", BASE_DIR)
NUM_FOLDS = int(os.getenv("NUM_FOLDS", "5"))

# App Settings - allow all origins by default so Vercel frontend, ngrok, and local dev can connect
_raw_cors = os.getenv("CORS_ORIGINS", "*")
CORS_ORIGINS = ["*"] if _raw_cors == "*" else [o.strip() for o in _raw_cors.split(",") if o.strip()]
ALLOWED_TASKS = ["vowels", "numbers", "ddk", "words", "sentences", "spontaneous"]
ALLOWED_LANGUAGES = ["english", "telugu"]
TOTAL_TASKS = 6
TARGET_SAMPLE_RATE = 16000
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MAX_AUDIO_SECONDS = 75

# ── Hospital access codes ──────────────────────────────────────────
# Each code maps to the folder name that hospital's data is saved under
# (audio_storage/<folder>/...). Codes are case-insensitive.
# Override on the server with env var, e.g.
#   SITE_CODES={"HOSP1":"hospital_1","HOSP2":"hospital_2"}
_DEFAULT_SITE_CODES = {
    "APOLLO_DRBINDU": "hospital_1",  # existing hospital
    "HOSP2": "hospital_2",  # US hospital
}
_raw_sites = os.getenv("SITE_CODES")
_sites = json.loads(_raw_sites) if _raw_sites else _DEFAULT_SITE_CODES
SITE_CODES = {}
for _code, _folder in _sites.items():
    _folder = str(_folder).strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", _folder):
        raise ValueError(f"Invalid site folder name in SITE_CODES: {_folder!r}")
    SITE_CODES[str(_code).strip().upper()] = _folder


def resolve_site(code):
    """Return the site folder for an access code, or None if the code is wrong."""
    return SITE_CODES.get((code or "").strip().upper())

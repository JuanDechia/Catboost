import os
from pathlib import Path

# ── paths ──────────────────────────────────────────────────────────────────
BASE_DIR     = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parents[1]          # New-Start/

# OOS dataset used for post-training evaluation
DATA_FILE_PATH = str(PROJECT_ROOT / 'data' / 'processed' / 'out-of-sample_dataset.csv')

# Directory where the latest CatBoost baseline run saved its models
MODEL_DIR_PATH = str(PROJECT_ROOT / 'models' / 'catboost' / 'baseline_run')

# Flask app internal SQLite (stores analysis results for the dashboard)
DATABASE_URL = 'sqlite:///' + str(BASE_DIR / 'model_analyzer.db')


# ── Flask config classes ───────────────────────────────────────────────────
class Config:
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'dev-secret-key'
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    SQLALCHEMY_DATABASE_URI = DATABASE_URL
    DATA_FILE_PATH  = DATA_FILE_PATH
    MODEL_DIR_PATH  = MODEL_DIR_PATH

class DevelopmentConfig(Config):
    DEBUG = True

class ProductionConfig(Config):
    DEBUG = False
    SQLALCHEMY_DATABASE_URI = os.environ.get('DATABASE_URL') or DATABASE_URL

config = {
    'development': DevelopmentConfig,
    'production':  ProductionConfig,
    'default':     DevelopmentConfig,
}
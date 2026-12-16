
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = ROOT / "artifacts"
DATA_DIR = ROOT / "data"
MODEL_PATH = ARTIFACTS_DIR / "fraud_model.joblib"
METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"
REFERENCE_PATH = ARTIFACTS_DIR / "reference_features.csv"
TEST_SAMPLE_PATH = ARTIFACTS_DIR / "demo_test_sample.csv"
DB_PATH = ARTIFACTS_DIR / "fraud_alerts.db"

TARGET = "Class"
TIME_COLUMN = "Time"
RANDOM_STATE = 42

FEATURE_COLUMNS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
EXPECTED_COLUMNS = FEATURE_COLUMNS + [TARGET]

from pathlib import Path


APP_NAME = "ERA: Employee Retention Assistant"
DATA_PATH = Path("HR Employee Attrition.csv")
ARTIFACT_DIR = Path("artifacts")
MODEL_PATH = ARTIFACT_DIR / "random_forest_attrition_model.joblib"
PREPROCESSOR_PATH = ARTIFACT_DIR / "attrition_preprocessor.joblib"
METADATA_PATH = ARTIFACT_DIR / "model_metadata.joblib"

TARGET_COLUMN = "Attrition"
ID_COLUMN = "EmployeeNumber"

EXCLUDED_FEATURES = {
    TARGET_COLUMN,
    ID_COLUMN,
    "EmployeeCount",
    "StandardHours",
    "Over18",
}

HIGH_RISK_THRESHOLD = 0.55
MEDIUM_RISK_THRESHOLD = 0.30

SATISFACTION_LABELS = {
    1: "Low",
    2: "Medium-Low",
    3: "Medium-High",
    4: "High",
}

RISK_COLORS = {
    "High": "#b42318",
    "Medium": "#b54708",
    "Low": "#027a48",
}


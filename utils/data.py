import pandas as pd

from utils.config import DATA_PATH, EXCLUDED_FEATURES, HIGH_RISK_THRESHOLD, MEDIUM_RISK_THRESHOLD


def load_attrition_data(path=DATA_PATH) -> pd.DataFrame:
    data = pd.read_csv(path)
    if "Attrition" not in data.columns:
        raise ValueError("Dataset must include an Attrition column.")
    return data


def get_feature_columns(data: pd.DataFrame) -> list[str]:
    return [column for column in data.columns if column not in EXCLUDED_FEATURES]


def target_to_binary(series: pd.Series) -> pd.Series:
    return series.map({"No": 0, "Yes": 1}).astype(int)


def add_risk_labels(scored: pd.DataFrame) -> pd.DataFrame:
    def label(probability: float) -> str:
        if probability >= HIGH_RISK_THRESHOLD:
            return "High"
        if probability >= MEDIUM_RISK_THRESHOLD:
            return "Medium"
        return "Low"

    scored = scored.copy()
    scored["RiskLevel"] = scored["AttritionProbability"].apply(label)
    scored["RiskScore"] = (scored["AttritionProbability"] * 100).round(1)
    return scored


def format_employee_label(row: pd.Series) -> str:
    return (
        f"#{int(row['EmployeeNumber'])} - {row['JobRole']} - "
        f"{row['Department']} ({row['RiskScore']:.1f}%)"
    )


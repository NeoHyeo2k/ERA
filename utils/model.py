from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from utils.config import ARTIFACT_DIR, METADATA_PATH, MODEL_PATH, PREPROCESSOR_PATH
from utils.data import add_risk_labels, get_feature_columns, target_to_binary


@dataclass
class ModelBundle:
    model: RandomForestClassifier
    preprocessor: ColumnTransformer
    metadata: dict


def _make_one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def _build_preprocessor(data: pd.DataFrame, feature_columns: list[str]) -> ColumnTransformer:
    feature_frame = data[feature_columns]
    categorical_features = feature_frame.select_dtypes(include=["object", "category"]).columns.tolist()
    numeric_features = [column for column in feature_columns if column not in categorical_features]

    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", _make_one_hot_encoder(), categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def _get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    try:
        return preprocessor.get_feature_names_out().tolist()
    except Exception:
        return []


def train_and_save_model(data: pd.DataFrame) -> ModelBundle:
    ARTIFACT_DIR.mkdir(exist_ok=True)

    feature_columns = get_feature_columns(data)
    X = data[feature_columns]
    y = target_to_binary(data["Attrition"])

    preprocessor = _build_preprocessor(data, feature_columns)
    X_processed = preprocessor.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_processed,
        y,
        test_size=0.22,
        random_state=42,
        stratify=y,
    )

    model = RandomForestClassifier(
        n_estimators=450,
        max_depth=9,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=1,
    )
    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = model.predict(X_test)
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 3),
        "f1": round(float(f1_score(y_test, predictions)), 3),
        "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 3),
    }

    model.fit(X_processed, y)

    categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()
    numeric_features = [column for column in feature_columns if column not in categorical_features]
    metadata = {
        "feature_columns": feature_columns,
        "categorical_features": categorical_features,
        "numeric_features": numeric_features,
        "transformed_feature_names": _get_feature_names(preprocessor),
        "metrics": metrics,
        "class_order": model.classes_.tolist(),
        "sklearn_version": sklearn.__version__,
    }

    joblib.dump(model, MODEL_PATH)
    joblib.dump(preprocessor, PREPROCESSOR_PATH)
    joblib.dump(metadata, METADATA_PATH)

    return ModelBundle(model=model, preprocessor=preprocessor, metadata=metadata)


def load_model_bundle() -> ModelBundle | None:
    paths = [MODEL_PATH, PREPROCESSOR_PATH, METADATA_PATH]
    if not all(Path(path).exists() for path in paths):
        return None

    metadata = joblib.load(METADATA_PATH)
    if metadata.get("sklearn_version") != sklearn.__version__:
        return None

    return ModelBundle(
        model=joblib.load(MODEL_PATH),
        preprocessor=joblib.load(PREPROCESSOR_PATH),
        metadata=metadata,
    )


def load_or_train_model(data: pd.DataFrame, force_train: bool = False) -> ModelBundle:
    if not force_train:
        bundle = load_model_bundle()
        if bundle is not None:
            return bundle
    return train_and_save_model(data)


def score_employees(data: pd.DataFrame, bundle: ModelBundle) -> pd.DataFrame:
    feature_columns = bundle.metadata["feature_columns"]
    X = data[feature_columns]
    transformed = bundle.preprocessor.transform(X)
    probabilities = bundle.model.predict_proba(transformed)[:, _positive_class_index(bundle)]

    scored = data.copy()
    scored["AttritionProbability"] = np.round(probabilities, 4)
    return add_risk_labels(scored)


def _positive_class_index(bundle: ModelBundle) -> int:
    classes = list(bundle.model.classes_)
    return classes.index(1) if 1 in classes else 1

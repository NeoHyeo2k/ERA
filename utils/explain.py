from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

import numpy as np
import pandas as pd

from utils.model import ModelBundle, _positive_class_index


def _to_dense(matrix):
    return matrix.toarray() if hasattr(matrix, "toarray") else matrix


def _class_shap_values(shap_values, class_index: int):
    if isinstance(shap_values, list):
        return np.asarray(shap_values[class_index])[0]

    values = np.asarray(shap_values)
    if values.ndim == 3 and values.shape[-1] > class_index:
        return values[0, :, class_index]
    if values.ndim == 3 and values.shape[0] > class_index:
        return values[class_index, 0, :]
    return values[0]


def _readable_feature_name(transformed_name: str, bundle: ModelBundle) -> tuple[str, str]:
    clean = transformed_name.replace("num__", "").replace("cat__", "")
    for column in bundle.metadata.get("categorical_features", []):
        prefix = f"{column}_"
        if clean.startswith(prefix):
            return column, f"{_titleize(column)}: {clean.removeprefix(prefix)}"
    return clean, _titleize(clean)


def _titleize(value: str) -> str:
    pieces = []
    current = ""
    for character in value:
        if character.isupper() and current:
            pieces.append(current)
            current = character
        else:
            current += character
    if current:
        pieces.append(current)
    return " ".join(pieces).replace("_", " ")


def _fallback_contributions(transformed: np.ndarray, bundle: ModelBundle) -> np.ndarray:
    class_index = _positive_class_index(bundle)
    base_probability = bundle.model.predict_proba(transformed)[:, class_index][0]
    contributions = []

    for index in range(transformed.shape[1]):
        perturbed = transformed.copy()
        perturbed[0, index] = 0
        perturbed_probability = bundle.model.predict_proba(perturbed)[:, class_index][0]
        contributions.append(base_probability - perturbed_probability)

    return np.asarray(contributions)


def _should_try_shap() -> bool:
    try:
        shap_version = version("shap")
    except PackageNotFoundError:
        return False

    numpy_major = int(np.__version__.split(".", maxsplit=1)[0])
    shap_parts = shap_version.split(".", maxsplit=2)
    shap_major = int(shap_parts[0])
    shap_minor = int(shap_parts[1]) if len(shap_parts) > 1 else 0

    return not (numpy_major >= 2 and (shap_major, shap_minor) < (0, 45))


def _shap_contributions(transformed: np.ndarray, bundle: ModelBundle) -> tuple[np.ndarray, str]:
    if not _should_try_shap():
        return _fallback_contributions(transformed, bundle), "Local perturbation fallback"

    try:
        import shap

        explainer = shap.TreeExplainer(bundle.model)
        shap_values = explainer.shap_values(transformed)
        return _class_shap_values(shap_values, _positive_class_index(bundle)), "SHAP TreeExplainer"
    except Exception:
        return _fallback_contributions(transformed, bundle), "Local perturbation fallback"


def explain_employee(employee: pd.DataFrame, bundle: ModelBundle, max_factors: int = 8) -> pd.DataFrame:
    feature_columns = bundle.metadata["feature_columns"]
    transformed = _to_dense(bundle.preprocessor.transform(employee[feature_columns]))
    feature_names = bundle.metadata.get("transformed_feature_names") or bundle.preprocessor.get_feature_names_out()
    class_values, method = _shap_contributions(transformed, bundle)

    rows = []
    transformed_values = transformed[0]
    categorical_columns = bundle.metadata.get("categorical_features", [])

    for index, (transformed_name, contribution) in enumerate(zip(feature_names, class_values)):
        clean_name = str(transformed_name).replace("cat__", "")
        is_inactive_category = any(
            clean_name.startswith(f"{column}_") and abs(float(transformed_values[index])) < 1e-9
            for column in categorical_columns
        )
        if is_inactive_category:
            continue

        source_feature, label = _readable_feature_name(str(transformed_name), bundle)
        rows.append(
            {
                "feature": source_feature,
                "factor": label,
                "contribution": float(contribution),
                "abs_contribution": abs(float(contribution)),
                "direction": "Increases risk" if contribution > 0 else "Lowers risk",
                "method": method,
            }
        )

    explanation = pd.DataFrame(rows)
    explanation = explanation.sort_values("abs_contribution", ascending=False).head(max_factors)
    return explanation.reset_index(drop=True)

# ERA: Employee Retention Assistant

Local Streamlit app for an entrepreneurship course pitch demo using the IBM HR Analytics Employee Attrition dataset.

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app trains and saves a Random Forest classifier on first run:

- `artifacts/random_forest_attrition_model.joblib`
- `artifacts/attrition_preprocessor.joblib`
- `artifacts/model_metadata.joblib`

If the scikit-learn version changes between training and running the app, ERA automatically ignores the old saved artifacts and retrains them in the current environment. This prevents `InconsistentVersionWarning` and incompatible unpickled estimator errors.

For environments with NumPy 2.x, use the pinned SHAP version in `requirements.txt`. If SHAP is still unavailable or its compiled extension is incompatible, the employee pages automatically fall back to a local perturbation explanation so the demo remains usable.

## Pages

- Executive Dashboard
- Employee Risk Profile
- AI Recommendation

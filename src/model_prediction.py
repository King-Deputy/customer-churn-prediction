"""Reusable preprocessing, inference, and SHAP helpers for the churn model."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"
BASE_MODEL_PATH = MODEL_DIR / "tuned_random_forest.joblib"
PIPELINE_PATH = MODEL_DIR / "customer_churn_pipeline.joblib"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "telco_processed.csv"
TRAIN_FEATURES_PATH = PROJECT_ROOT / "data" / "interim" / "telco_train_features.csv"
TEST_FEATURES_PATH = PROJECT_ROOT / "data" / "interim" / "telco_test_features.csv"

TARGET = "Encoded Churn Label"
ADDON_COLUMNS = [
    "Multiple Lines",
    "Online Security",
    "Online Backup",
    "Device Protection",
    "Tech Support",
    "Streaming TV",
    "Streaming Movies",
]
RAW_INPUT_COLUMNS = [
    "Gender",
    "Senior Citizen",
    "Partner",
    "Dependents",
    "Tenure Months",
    "Phone Service",
    "Multiple Lines",
    "Internet Service",
    "Online Security",
    "Online Backup",
    "Device Protection",
    "Tech Support",
    "Streaming TV",
    "Streaming Movies",
    "Contract",
    "Paperless Billing",
    "Payment Method",
    "Monthly Charges",
    "Total Charges",
]
NUMERIC_INPUT_COLUMNS = {"Tenure Months", "Monthly Charges", "Total Charges"}
ALLOWED_CATEGORIES = {
    "Gender": {"Female", "Male"},
    "Senior Citizen": {"No", "Yes"},
    "Partner": {"No", "Yes"},
    "Dependents": {"No", "Yes"},
    "Phone Service": {"No", "Yes"},
    "Multiple Lines": {"No", "No phone service", "Yes"},
    "Internet Service": {"DSL", "Fiber optic", "No", "Cable"},
    "Online Security": {"No", "No internet service", "Yes"},
    "Online Backup": {"No", "No internet service", "Yes"},
    "Device Protection": {"No", "No internet service", "Yes"},
    "Tech Support": {"No", "No internet service", "Yes"},
    "Streaming TV": {"No", "No internet service", "Yes"},
    "Streaming Movies": {"No", "No internet service", "Yes"},
    "Contract": {"Month-to-month", "One year", "Two year"},
    "Paperless Billing": {"No", "Yes"},
    "Payment Method": {
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    },
}


def _add_engineered_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply the exact feature engineering used before model training."""
    missing = set(RAW_INPUT_COLUMNS).difference(frame.columns)
    if missing:
        raise ValueError(f"Customer input is missing required fields: {sorted(missing)}")

    engineered = frame.loc[:, RAW_INPUT_COLUMNS].copy()
    engineered["Tenure Group"] = pd.cut(
        engineered["Tenure Months"],
        bins=[-1, 12, 24, 48, 60, np.inf],
        labels=["0-12", "13-24", "25-48", "49-60", "61+"],
    )
    engineered["Has Household"] = (
        engineered["Partner"].eq("Yes") | engineered["Dependents"].eq("Yes")
    ).astype("int8")
    engineered["Service Count"] = (
        engineered["Phone Service"].eq("Yes").astype("int8")
        + engineered["Internet Service"].ne("No").astype("int8")
        + engineered[ADDON_COLUMNS].eq("Yes").sum(axis=1).astype("int8")
    )
    engineered["Monthly Charges per Service"] = (
        engineered["Monthly Charges"] / engineered["Service Count"].clip(lower=1)
    )
    return engineered


def prepare_customer_features(customer: Mapping[str, Any]) -> pd.DataFrame:
    """Validate a customer payload and produce model-ready raw predictors."""
    missing = set(RAW_INPUT_COLUMNS).difference(customer)
    extra = set(customer).difference(RAW_INPUT_COLUMNS)
    if missing:
        raise ValueError(f"Customer input is missing required fields: {sorted(missing)}")
    if extra:
        raise ValueError(f"Unexpected customer fields: {sorted(extra)}")

    normalized: dict[str, Any] = {}
    for column in RAW_INPUT_COLUMNS:
        value = customer[column]
        if column in NUMERIC_INPUT_COLUMNS:
            if isinstance(value, bool):
                raise ValueError(f"{column} must be a number.")
            try:
                number = float(value)
            except (TypeError, ValueError) as error:
                raise ValueError(f"{column} must be a number.") from error
            if not np.isfinite(number) or number < 0:
                raise ValueError(f"{column} must be a finite, non-negative number.")
            if column == "Tenure Months" and (not number.is_integer() or number > 72):
                raise ValueError("Tenure Months must be a whole number between 0 and 72.")
            normalized[column] = int(number) if column == "Tenure Months" else number
        else:
            if not isinstance(value, str) or not value:
                raise ValueError(f"{column} must be a non-empty category.")
            if value not in ALLOWED_CATEGORIES[column]:
                raise ValueError(
                    f"Unsupported value {value!r} for {column}. "
                    f"Allowed values: {sorted(ALLOWED_CATEGORIES[column])}"
                )
            normalized[column] = value

    return _add_engineered_features(pd.DataFrame([normalized]))


def build_fitted_pipeline(
    processed_data_path: Path = PROCESSED_DATA_PATH,
    base_model_path: Path = BASE_MODEL_PATH,
) -> Pipeline:
    """Recreate fitted preprocessing and attach the existing classifier.

    The classifier is loaded as-is and is never refitted. Reconstructed
    preprocessing is checked against the saved feature splits before use.
    """
    if not processed_data_path.exists():
        raise FileNotFoundError(f"Processed training data not found: {processed_data_path}")
    if not base_model_path.exists():
        raise FileNotFoundError(f"Existing fitted classifier not found: {base_model_path}")

    data = pd.read_csv(processed_data_path)
    required = {TARGET, "Churn Label", "Churn Value"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Processed dataset is missing columns: {sorted(missing)}")
    if not data["Churn Value"].eq(data[TARGET]).all():
        raise ValueError("Churn Value and Encoded Churn Label do not match.")

    raw_features = data.drop(columns=[TARGET, "Churn Label", "Churn Value"])
    features = _add_engineered_features(raw_features)
    target = data[TARGET].astype("int8")
    numeric_features = features.select_dtypes(include="number").columns.tolist()
    categorical_features = [
        column for column in features.columns if column not in numeric_features
    ]

    X_train, X_test, _, _ = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=123,
        stratify=target,
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_features,
            ),
        ]
    )
    preprocessor.fit(X_train)
    preprocessor.set_output(transform="pandas")

    classifier = joblib.load(base_model_path)
    feature_names = preprocessor.get_feature_names_out()
    if not np.array_equal(feature_names, classifier.feature_names_in_):
        raise ValueError("Reconstructed preprocessing feature order differs from model.")

    for feature_path, split in [(TRAIN_FEATURES_PATH, X_train), (TEST_FEATURES_PATH, X_test)]:
        if feature_path.exists():
            saved = pd.read_csv(feature_path)
            saved_features = saved.drop(columns=[TARGET]).to_numpy()
            reconstructed = preprocessor.transform(split)
            if not np.allclose(reconstructed, saved_features, rtol=0, atol=1e-12):
                raise ValueError(
                    f"Reconstructed preprocessing does not match {feature_path.name}."
                )

    pipeline = Pipeline(
        steps=[("preprocessor", preprocessor), ("classifier", classifier)]
    )
    return pipeline


def save_fitted_pipeline(
    output_path: Path = PIPELINE_PATH,
    processed_data_path: Path = PROCESSED_DATA_PATH,
    base_model_path: Path = BASE_MODEL_PATH,
) -> Path:
    """Build and persist the inference pipeline."""
    pipeline = build_fitted_pipeline(processed_data_path, base_model_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, output_path)
    return output_path


def load_pipeline(model_path: Path = PIPELINE_PATH) -> Pipeline:
    """Load the committed inference pipeline with basic integrity checks."""
    if not model_path.exists():
        raise FileNotFoundError(f"Churn prediction pipeline not found: {model_path}")
    model = joblib.load(model_path)
    if not isinstance(model, Pipeline) or not {
        "preprocessor",
        "classifier",
    }.issubset(model.named_steps):
        raise TypeError("Saved model must be a preprocessing/classifier Pipeline.")
    if not np.array_equal(model.named_steps["classifier"].classes_, [0, 1]):
        raise ValueError("Saved classifier classes must be ordered as retention=0, churn=1.")
    return model


def predict_customer(
    customer: Mapping[str, Any],
    model: Pipeline | None = None,
    threshold: float = 0.5,
    low_risk_cutoff: float = 0.3,
    high_risk_cutoff: float = 0.7,
) -> dict[str, Any]:
    """Return a predicted class, probability, and operational risk band."""
    if not 0 < threshold < 1:
        raise ValueError("Classification threshold must be between 0 and 1.")
    if not 0 <= low_risk_cutoff < high_risk_cutoff <= 1:
        raise ValueError("Risk cutoffs must satisfy 0 <= low < high <= 1.")
    pipeline = model if model is not None else load_pipeline()
    features = prepare_customer_features(customer)
    churn_probability = float(pipeline.predict_proba(features)[0, 1])
    prediction = int(churn_probability >= threshold)
    if churn_probability < low_risk_cutoff:
        risk = "Low"
    elif churn_probability < high_risk_cutoff:
        risk = "Medium"
    else:
        risk = "High"
    return {
        "prediction": prediction,
        "predicted_label": "Likely to churn" if prediction else "Likely to remain",
        "churn_probability": churn_probability,
        "retention_probability": 1.0 - churn_probability,
        "risk": risk,
        "threshold": threshold,
    }


def explain_customer(
    customer: Mapping[str, Any],
    model: Pipeline | None = None,
    top_n: int = 8,
) -> dict[str, Any]:
    """Explain one prediction with SHAP values for the churn probability."""
    if top_n < 1:
        raise ValueError("top_n must be positive.")
    import shap

    pipeline = model if model is not None else load_pipeline()
    features = prepare_customer_features(customer)
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    transformed = pd.DataFrame(
        preprocessor.transform(features),
        columns=preprocessor.get_feature_names_out(),
        index=features.index,
    )
    explainer = shap.TreeExplainer(classifier)
    explanation = explainer(transformed, check_additivity=False)
    values = np.asarray(explanation.values)
    base_values = np.asarray(explanation.base_values)
    if values.ndim == 3:
        churn_values = values[0, :, 1]
        base_value = float(base_values.reshape(1, -1)[0, 1])
    elif values.ndim == 2:
        churn_values = values[0]
        base_value = float(base_values.reshape(-1)[0])
    else:
        raise ValueError(f"Unexpected SHAP output dimensions: {values.shape}")

    churn_probability = float(pipeline.predict_proba(features)[0, 1])
    if not np.isclose(base_value + churn_values.sum(), churn_probability, atol=1e-5):
        raise ValueError("SHAP attributions do not reconcile with the churn probability.")

    feature_labels = {
        name: name.removeprefix("num__")
        for name in transformed.columns
        if name.startswith("num__")
    }
    encoder = preprocessor.named_transformers_["cat"]
    encoded_feature_names = encoder.get_feature_names_out()
    offset = 0
    for feature_name, categories in zip(
        encoder.feature_names_in_, encoder.categories_
    ):
        selected_category = features.iloc[0][feature_name]
        display_name = f"{feature_name} (selected: {selected_category})"
        for encoded_name in encoded_feature_names[offset : offset + len(categories)]:
            feature_labels[f"cat__{encoded_name}"] = display_name
        offset += len(categories)

    grouped_values: dict[str, float] = {}
    for feature_name, value in zip(transformed.columns, churn_values):
        display_name = feature_labels.get(feature_name, feature_name)
        grouped_values[display_name] = grouped_values.get(display_name, 0.0) + float(
            value
        )
    ranked = pd.Series(grouped_values).sort_values(key=np.abs, ascending=False)
    return {
        "base_value": base_value,
        "prediction": churn_probability,
        "sum_shap_values": float(churn_values.sum()),
        "output_scale": "probability",
        "contribution_level": "input feature; one-hot values are grouped by field",
        "contributions": [
            {"feature": str(name), "value": float(value)}
            for name, value in ranked.head(top_n).items()
        ],
        "feature_names": transformed.columns.tolist(),
    }


if __name__ == "__main__":
    print(f"Saved inference pipeline to {save_fitted_pipeline()}")

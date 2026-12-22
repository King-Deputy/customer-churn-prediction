import pytest

from src.model_prediction import (
    PIPELINE_PATH,
    explain_customer,
    load_pipeline,
    predict_customer,
    prepare_customer_features,
)


@pytest.fixture
def customer():
    return {
        "Gender": "Female",
        "Senior Citizen": "No",
        "Partner": "No",
        "Dependents": "No",
        "Tenure Months": 2,
        "Phone Service": "Yes",
        "Multiple Lines": "No",
        "Internet Service": "Fiber optic",
        "Online Security": "No",
        "Online Backup": "No",
        "Device Protection": "No",
        "Tech Support": "No",
        "Streaming TV": "No",
        "Streaming Movies": "No",
        "Contract": "Month-to-month",
        "Paperless Billing": "Yes",
        "Payment Method": "Electronic check",
        "Monthly Charges": 70.7,
        "Total Charges": 151.65,
    }


def test_pipeline_loads_with_expected_model_and_features():
    assert PIPELINE_PATH.exists()
    model = load_pipeline()
    assert type(model.named_steps["classifier"]).__name__ == "RandomForestClassifier"
    assert len(model.named_steps["classifier"].feature_names_in_) == 54


def test_valid_profile_returns_probabilities_and_thresholded_prediction(customer):
    result = predict_customer(customer)

    assert result["prediction"] in (0, 1)
    assert 0.0 <= result["churn_probability"] <= 1.0
    assert 0.0 <= result["retention_probability"] <= 1.0
    assert result["churn_probability"] + result["retention_probability"] == pytest.approx(1.0)
    assert result["risk"] in {"Low", "Medium", "High"}


def test_missing_and_invalid_customer_inputs_are_rejected(customer):
    missing = dict(customer)
    del missing["Contract"]
    with pytest.raises(ValueError, match="missing required fields"):
        prepare_customer_features(missing)

    invalid = dict(customer, **{"Tenure Months": 73})
    with pytest.raises(ValueError, match="between 0 and 72"):
        prepare_customer_features(invalid)


def test_unseen_valid_category_is_handled_by_encoder(customer):
    customer["Internet Service"] = "Cable"
    result = predict_customer(customer)
    assert 0.0 <= result["churn_probability"] <= 1.0


def test_shap_explanation_matches_model_probability(customer):
    customer["Contract"] = "One year"
    result = explain_customer(customer, top_n=54)

    assert result["output_scale"] == "probability"
    assert len(result["feature_names"]) == 54
    assert result["contribution_level"] == (
        "input feature; one-hot values are grouped by field"
    )
    contribution_names = [item["feature"] for item in result["contributions"]]
    assert "Contract (selected: One year)" in contribution_names
    assert not any(name.startswith("Contract_") for name in contribution_names)
    assert sum(item["value"] for item in result["contributions"]) == pytest.approx(
        result["sum_shap_values"], abs=1e-5
    )
    assert result["base_value"] + result["sum_shap_values"] == pytest.approx(
        result["prediction"], abs=1e-5
    )

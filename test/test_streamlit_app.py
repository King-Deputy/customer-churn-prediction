from pathlib import Path

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_streamlit_prediction_and_explanation_flow():
    app = AppTest.from_file(
        str(PROJECT_ROOT / "app" / "streamlit_app.py"),
        default_timeout=120,
    ).run()
    app.radio[0].set_value("Churn prediction").run()
    visible_captions = {caption.value for caption in app.caption}
    assert "The customer's recorded gender." in visible_captions
    assert "Number of months the customer has been with the company." in visible_captions
    assert "Whether the customer subscribes to home phone service." in visible_captions
    assert "© 2026 Sodiq Akogun" in visible_captions

    categorical_values = {
        "Gender": "Female",
        "Senior Citizen": "No",
        "Partner": "No",
        "Dependents": "No",
        "Contract": "Month-to-month",
        "Paperless Billing": "Yes",
        "Payment Method": "Electronic check",
        "Phone Service": "Yes",
        "Online Security": "No",
        "Tech Support": "No",
        "Multiple Lines": "No",
        "Online Backup": "No",
        "Streaming TV": "No",
        "Internet Service": "Fiber optic",
        "Device Protection": "No",
        "Streaming Movies": "No",
    }
    for control in app.selectbox:
        control.set_value(categorical_values[control.label])
    for label, value in (
        ("Tenure (months)", 2),
        ("Monthly charges", 70.7),
        ("Total charges to date", 151.65),
    ):
        next(control for control in app.number_input if control.label == label).set_value(
            value
        )

    app.button[0].click().run()

    assert not app.exception
    assert not app.error
    assert len(app.metric) == 3
    assert app.metric[1].label == "Estimated churn probability"

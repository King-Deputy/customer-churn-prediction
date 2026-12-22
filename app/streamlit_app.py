from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model_prediction import (  # noqa: E402
    ALLOWED_CATEGORIES,
    PIPELINE_PATH,
    explain_customer,
    load_pipeline,
    predict_customer,
)

st.set_page_config(
    page_title="Telco Churn Risk",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

FIELD_DESCRIPTIONS = {
    "Gender": "The customer's recorded gender.",
    "Senior Citizen": "Whether the customer is aged 65 or over.",
    "Partner": "Whether the customer has a partner.",
    "Dependents": (
        "Whether the customer lives with dependants, such as children, parents "
        "or grandparents."
    ),
    "Tenure Months": "Number of months the customer has been with the company.",
    "Phone Service": "Whether the customer subscribes to home phone service.",
    "Multiple Lines": "Whether the customer subscribes to multiple telephone lines.",
    "Internet Service": "The type of internet service the customer subscribes to, if any.",
    "Online Security": (
        "Whether the customer subscribes to the provider's online security service."
    ),
    "Online Backup": (
        "Whether the customer subscribes to the provider's online backup service."
    ),
    "Device Protection": (
        "Whether the customer subscribes to a protection plan for their internet "
        "equipment."
    ),
    "Tech Support": (
        "Whether the customer subscribes to the provider's technical support service."
    ),
    "Streaming TV": (
        "Whether the customer streams television programmes from a third-party "
        "provider using the internet service. The company charges no additional fee."
    ),
    "Streaming Movies": (
        "Whether the customer streams films from a third-party provider using the "
        "internet service. The company charges no additional fee."
    ),
    "Contract": "The customer's current contract term.",
    "Paperless Billing": "Whether the customer has chosen paperless billing.",
    "Payment Method": "How the customer pays their bill.",
    "Monthly Charges": "Current monthly charge for all the customer's services.",
    "Total Charges": "Total charges accrued by the end of the current quarter.",
}


@st.cache_resource
def get_model():
    return load_pipeline()


def render_field_heading(name: str) -> None:
    st.markdown(f"**{name}**")
    st.caption(FIELD_DESCRIPTIONS[name])


def reset_form() -> None:
    for key in list(st.session_state):
        if key.startswith("customer_"):
            del st.session_state[key]


def render_customer_form() -> dict | None:
    customer = {}
    with st.form("customer_prediction_form"):
        st.subheader("Customer profile")
        demographic, account = st.columns(2)
        with demographic:
            st.markdown("**Demographics and tenure**")
            for name in ("Gender", "Senior Citizen", "Partner", "Dependents"):
                render_field_heading(name)
                customer[name] = st.selectbox(
                    name,
                    sorted(ALLOWED_CATEGORIES[name]),
                    index=None,
                    placeholder=f"Choose {name.lower()}",
                    key=f"customer_{name}",
                    label_visibility="collapsed",
                )
            render_field_heading("Tenure Months")
            customer["Tenure Months"] = st.number_input(
                "Tenure (months)",
                min_value=0,
                max_value=72,
                value=None,
                step=1,
                key="customer_Tenure Months",
                label_visibility="collapsed",
                help="Whole months with the provider (0-72).",
            )
        with account:
            st.markdown("**Contract and billing**")
            for name in ("Contract", "Paperless Billing", "Payment Method"):
                render_field_heading(name)
                customer[name] = st.selectbox(
                    name,
                    sorted(ALLOWED_CATEGORIES[name]),
                    index=None,
                    placeholder=f"Choose {name.lower()}",
                    key=f"customer_{name}",
                    label_visibility="collapsed",
                )
            render_field_heading("Monthly Charges")
            customer["Monthly Charges"] = st.number_input(
                "Monthly charges",
                min_value=0.0,
                value=None,
                step=1.0,
                key="customer_Monthly Charges",
                label_visibility="collapsed",
            )
            render_field_heading("Total Charges")
            customer["Total Charges"] = st.number_input(
                "Total charges to date",
                min_value=0.0,
                value=None,
                step=10.0,
                key="customer_Total Charges",
                label_visibility="collapsed",
            )

        st.markdown("**Subscribed services**")
        service_columns = st.columns(3)
        service_fields = (
            "Phone Service",
            "Multiple Lines",
            "Internet Service",
            "Online Security",
            "Online Backup",
            "Device Protection",
            "Tech Support",
            "Streaming TV",
            "Streaming Movies",
        )
        for index, name in enumerate(service_fields):
            with service_columns[index % len(service_columns)]:
                render_field_heading(name)
                customer[name] = st.selectbox(
                    name,
                    sorted(ALLOWED_CATEGORIES[name]),
                    index=None,
                    placeholder=f"Choose {name.lower()}",
                    key=f"customer_{name}",
                    format_func=lambda value: (
                        "Fibre optic" if value == "Fiber optic" else value
                    ),
                    label_visibility="collapsed",
                )

        submitted = st.form_submit_button(
            "Estimate churn risk",
            type="primary",
            width="stretch",
        )
        st.form_submit_button(
            "Reset form",
            on_click=reset_form,
            width="stretch",
        )
    return customer if submitted else None


def render_prediction_page() -> None:
    st.title("Customer Churn Prediction")
    st.write(
        "Enter a customer profile to estimate churn risk. Inputs are processed "
        "with the same fitted feature transformations used by the final model."
    )
    with st.expander("Set operating thresholds", expanded=False):
        threshold = st.slider(
            "Churn classification threshold",
            min_value=0.05,
            max_value=0.95,
            value=0.50,
            step=0.05,
            help="A configurable decision point, not a statistically established optimum.",
        )
        low_cutoff, high_cutoff = st.columns(2)
        with low_cutoff:
            low_risk = st.slider(
                "Low-risk upper bound",
                min_value=0.0,
                max_value=0.9,
                value=0.30,
                step=0.05,
            )
        with high_cutoff:
            high_risk = st.slider(
                "High-risk lower bound",
                min_value=0.1,
                max_value=1.0,
                value=0.70,
                step=0.05,
            )
        if low_risk >= high_risk:
            st.error("The low-risk cutoff must be below the high-risk cutoff.")

    customer = render_customer_form()
    if customer is None:
        return
    if low_risk >= high_risk:
        return

    try:
        model = get_model()
        with st.spinner("Scoring customer profile..."):
            result = predict_customer(
                customer,
                model=model,
                threshold=threshold,
                low_risk_cutoff=low_risk,
                high_risk_cutoff=high_risk,
            )
        st.divider()
        st.subheader("Prediction")
        result_columns = st.columns(3)
        result_columns[0].metric("Model assessment", result["predicted_label"])
        result_columns[1].metric(
            "Estimated churn probability",
            f"{result['churn_probability']:.1%}",
        )
        result_columns[2].metric(
            "Estimated retention probability",
            f"{result['retention_probability']:.1%}",
        )
        st.info(
            f"Operational risk band: **{result['risk']}**. "
            f"The classification threshold is {result['threshold']:.0%}; "
            "risk bands are configurable operating categories, not calibrated business truths."
        )

        st.subheader("Factors influencing this prediction")
        with st.spinner("Calculating SHAP explanation..."):
            explanation = explain_customer(customer, model=model)
        contributions = pd.DataFrame(explanation["contributions"])
        contributions["direction"] = contributions["value"].map(
            lambda value: "Towards churn" if value > 0 else "Towards retention"
        )
        contributions["feature"] = contributions["feature"].str.replace(
            r"^(num__|cat__)", "", regex=True
        ).str.replace("_", " ")
        st.caption(
            "SHAP contributions are changes in predicted churn probability relative "
            "to the model baseline. Positive values push towards churn; negative "
            "values push towards retention. Categorical inputs are grouped across "
            "their encoded values and labelled with the category selected above."
        )
        st.dataframe(
            contributions.rename(
                columns={
                    "feature": "Feature",
                    "value": "SHAP contribution",
                    "direction": "Model direction",
                }
            ).style.format({"SHAP contribution": "{:+.4f}"}),
            hide_index=True,
            width="stretch",
        )
        chart = contributions.set_index("feature")["value"].sort_values()
        figure, axis = plt.subplots(figsize=(9, max(3.2, 0.38 * len(chart))))
        colors = ["#d95f59" if value > 0 else "#3584a7" for value in chart]
        chart.plot.barh(ax=axis, color=colors)
        axis.axvline(0, color="#555555", linewidth=0.8)
        axis.set_xlabel("Change in predicted churn probability")
        axis.set_ylabel("")
        axis.set_title("Top SHAP contributions")
        figure.tight_layout()
        st.pyplot(figure, clear_figure=True)
    except (FileNotFoundError, TypeError, ValueError) as error:
        st.error(str(error))


def render_explainability_page() -> None:
    st.title("How the model makes predictions")
    st.write(
        "SHAP explains the fitted model's behaviour. It does not show that a feature "
        "causes churn or that an intervention will prevent it."
    )
    for filename, caption in (
        (
            "shap_feature_importance_bar.png",
            "Global mean absolute SHAP importance. Larger values mean a feature has "
            "more influence on average; this chart does not show direction.",
        ),
        (
            "shap_summary_beeswarm.png",
            "Global SHAP summary. Positive SHAP values increase the churn output; "
            "negative values decrease it. Color indicates feature value.",
        ),
    ):
        figure_path = PROJECT_ROOT / "figures" / filename
        if figure_path.exists():
            st.image(str(figure_path), caption=caption, width="stretch")
        else:
            st.warning(f"Global explanation figure is unavailable: {filename}")
    st.markdown(
        """
        **Leading model signals:** contract type and tenure are especially
        influential, followed by dependent status, internet service, and support
        features. Month-to-month contracts and shorter tenure are commonly
        associated with increased churn scores in the model.

        **Limitations:** Correlated inputs can share attribution, explanations
        depend on the training reference data, and this analysis reflects model
        associations rather than causal effects. Validate any retention strategy
        with measured outcomes.
        """
    )


def render_overview() -> None:
    st.title("Telco customer churn")
    st.write(
        "A portfolio application demonstrating churn-risk scoring and local "
        "explanations for the IBM Telco Customer Churn dataset."
    )
    left, right = st.columns(2)
    left.metric("Final estimator", "Tuned Random Forest")
    right.metric("Holdout ROC-AUC", "0.850")
    st.markdown(
        """
        ### Use this application
        1. Open **Churn prediction** and enter a complete, hypothetical customer profile.
        2. Review churn/retention probabilities and the configurable risk band.
        3. Use the local SHAP contributions to understand which inputs moved this model's score.

        The final classifier was trained on 54 transformed predictors. The
        application reconstructs the original feature engineering and fitted
        preprocessing without retraining the classifier.
        """
    )
    if not PIPELINE_PATH.exists():
        st.warning(
            "The model pipeline artifact is missing. Build it with "
            "`python -m src.model_prediction` before running predictions."
        )


def main() -> None:
    st.sidebar.title("Customer Churn")
    page = st.sidebar.radio(
        "Navigation",
        ("Overview", "Churn prediction", "Explainability"),
    )
    st.sidebar.caption("Decision support only; not a guarantee of customer behaviour.")
    if page == "Overview":
        render_overview()
    elif page == "Churn prediction":
        render_prediction_page()
    else:
        render_explainability_page()
    st.divider()
    st.caption("© 2026 Sodiq Akogun")


if __name__ == "__main__":
    main()

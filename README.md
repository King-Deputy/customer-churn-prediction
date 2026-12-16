
# Customer Churn Prediction

> An end-to-end machine learning project that predicts customer churn using the IBM Telco Customer Churn dataset. This repository demonstrates a complete machine learning workflow, including data exploration, preprocessing, feature engineering, model development, evaluation, explainability, deployment, and reproducible software engineering practices.

![GitHub release](https://img.shields.io/github/v/release/King-Deputy/customer-churn-prediction?include_prereleases)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Project Overview

Customer churn is one of the most important business challenges for subscription-based companies. Predicting which customers are likely to leave enables organizations to implement proactive retention strategies, reduce customer attrition, and improve long-term profitability.

This project develops an end-to-end machine learning pipeline using the IBM Telco Customer Churn dataset. In addition to predictive modelling, the project emphasizes software engineering best practices such as modular code organization, reproducibility, version control, documentation, and deployment.

This repository is designed as both a portfolio project and a reusable template for future machine learning projects.

---

## Project Objectives

- Understand customer churn behaviour through exploratory analysis.
- Build a robust data preprocessing pipeline.
- Engineer predictive features.
- Train and compare multiple machine learning algorithms.
- Evaluate models using appropriate classification metrics.
- Interpret model predictions using Explainable AI (SHAP).
- Deploy the final model using Streamlit.
- Demonstrate professional Git and GitHub workflows.

---

## Dataset

**Dataset:** IBM Telco Customer Churn Dataset

Dataset Summary

| Attribute | Value |
|------------|-------|
| Records | 7,043 |
| Features | 33 |
| Target Variable | Churn Label |
| Churned Customers | 1,869 |
| Retained Customers | 5,174 |

The dataset contains customer demographic information, subscribed services, billing information, contract details, payment methods, customer lifetime value, and churn status.

---

## Repository Structure

```text
customer-churn-prediction/
│
├── app/
│   └── streamlit_app.py
├── config/
├── data/
│   ├── raw/
│   ├── interim/
│   ├── processed/
│   └── README.md
│
├── docs/
├── figures/
├── models/
├── notebooks/
├── outputs/
├── src/
├── test/
│
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt

---
```
## Technology Stack

| Category             | Technologies          |
| -------------------- | --------------------- |
| Programming Language | Python 3.12           |
| Data Analysis        | Pandas, NumPy         |
| Visualization        | Matplotlib, Plotly    |
| Machine Learning     | Scikit-learn, XGBoost |
| Explainability       | SHAP                  |
| Deployment           | Streamlit             |
| Version Control      | Git & GitHub          |
| IDE                  | Visual Studio Code    |

---

## Project Progress

### Completed

* [x] Repository setup
* [x] Project structure
* [x] Python virtual environment
* [x] Data acquisition
* [x] Data loading module
* [x] Data understanding
* [x] Exploratory data analysis
* [x] Data preprocessing
* [x] Feature engineering
* [x] Baseline machine learning models
* [x] Advanced machine learning models
* [x] Hyperparameter tuning
* [x] Model evaluation
* [x] Explainable AI (SHAP)

### Upcoming
* [ ] Streamlit Community Cloud deployment (requires repository connection)
* [ ] Ongoing model monitoring

---

## Current Release

| Version | Status      |
| ------- | ----------- |
| v0.6.0  | Pre-release |

Current milestone:

* Repository initialization
* IBM Telco dataset integration
* Data Understanding
* Exploratory Data Analysis
* Data Preprocessing
* Feature Engineering
* Baseline Modeling
* Advanced Modeling
* Model Evaluation
* Explainable AI

---

## Installation

Clone the repository

```bash
git clone https://github.com/King-Deputy/customer-churn-prediction.git
```

Navigate to the project directory

```bash
cd customer-churn-prediction
```

Create a virtual environment

```bash
python -m venv .venv
```

Activate the environment

### Windows (Git Bash)

```bash
source .venv/Scripts/activate
```

### Windows (PowerShell)

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Project

Launch Jupyter Lab

```bash
jupyter lab
```

Run the notebooks in the following order:

1. `01_data_understanding.ipynb`
2. `02_exploratory_data_analysis.ipynb`
3. `03_data_preprocessing.ipynb`
4. `04_feature_engineering.ipynb`
5. `05_baseline_modeling.ipynb`
6. `06_advanced_modeling.ipynb`
7. `07_explanable_ai.ipynb`

### Run the Streamlit application

The application reuses the fitted tuned Random Forest model. Its fitted numeric
scaler and categorical encoder are reconstructed deterministically from the
same processed training split used for model development; the classifier is
not retrained. The reconstructed transformations are checked against the
saved train/test feature matrices before the combined inference pipeline is
saved.

```bash
python -m pip install -r requirements.txt
python -m src.model_prediction
streamlit run app/streamlit_app.py
```

The deployable pipeline is `models/customer_churn_pipeline.joblib`. It is
versioned with the source so Streamlit Community Cloud can load it without
access to local data or a separate model store. Rebuilding the artifact with
`python -m src.model_prediction` requires the original processed dataset,
feature splits, and fitted base model to be available locally; these source
training files are intentionally not bundled with the deployment artifact.

For development and tests:

```bash
python -m pip install -r requirements-dev.txt
pytest
```

### Application and deployment

The Streamlit interface provides an overview, customer profile form, churn and
retention probabilities, configurable operational risk bands, global SHAP
figures, and local SHAP contributions for a submitted profile. The 0.5
classification threshold and low/medium/high risk cutoffs are user-configurable
operating choices, not statistically certified thresholds.

To deploy, connect the repository to Streamlit Community Cloud and set the
application entry point to `app/streamlit_app.py`. The committed model pipeline
and `requirements.txt` are used at build time. No live application URL is
available until a deployment is created and verified.

### Model results and explainability

The selected tuned Random Forest achieved holdout accuracy **0.767**, balanced
accuracy **0.770**, precision **0.543**, recall **0.775**, F1 **0.639**, and
ROC-AUC **0.850**. The SHAP analysis found contract type and tenure among the
most influential model features. SHAP describes model behavior and predictive
association; it does not establish causality or prove that a retention action
will prevent churn. The model can produce false positives and false negatives,
so its output should support—not replace—business review.

---

## Results

The project currently includes:

* Dataset profiling
* Missing value analysis
* Duplicate detection
* Target variable analysis
* Numerical feature exploration
* Categorical feature exploration
* Correlation analysis
* Business insights
* Data preprocessing pipeline
* Feature engineering
* Model development
* SHAP completed
* Model deployment in progress

---

## Roadmap


* Logistic Regression
* Decision Tree
* Random Forest
* XGBoost
* Hyperparameter optimisation
* SHAP explainability
* Streamlit deployment
* Model monitoring
* Docker support

---

## Future Improvements

* Continuous Integration (GitHub Actions)
* Docker containerization
* MLflow experiment tracking
* Automated model retraining
* Cloud deployment

---

## License

This project is licensed under the MIT License.

---

## Author

**Akogun Sodiq**

GitHub: https://github.com/King-Deputy

---

## Acknowledgements

* IBM Telco Customer Churn Dataset
* Scikit-learn
* XGBoost
* SHAP
* Streamlit

---

⭐ If you find this repository useful, consider starring it to support the project.

```
```

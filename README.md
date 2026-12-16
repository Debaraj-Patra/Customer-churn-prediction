# Telecom Customer Churn Prediction

## 🚀 Live Demo

**Try the application:** [customer churn Prediction App]https://customer-churn-prediction-ebschwbohdaf3dxhvoxxsx.streamlit.app/
An educational machine-learning project that estimates the likelihood of customer churn using the Telco Customer Churn dataset. The repository includes an exploratory-analysis notebook, serialized model artifacts, and a Streamlit interface for interactive predictions.

**Repository maintainer:** [Debaraj Patra](https://github.com/Debaraj-Patra)


## What is included

- Exploratory data analysis and model-training notebook
- Telco customer churn CSV dataset
- Trained Logistic Regression model, scaler, and model feature-column order
- Streamlit app for entering a customer profile and viewing a predicted churn probability
- Model-coefficient contribution view to help inspect which inputs push the prediction toward or away from churn

## Project workflow

1. Load the Telco Customer Churn dataset and inspect its columns and missing values.
2. Convert `TotalCharges` to numeric and fill blank entries with zero, as done in the supplied notebook.
3. Drop the `customerID` identifier.
4. One-hot encode categorical features with `drop_first=True`.
5. Split into training and test sets using a stratified 80/20 split.
6. Standardize `SeniorCitizen`, `tenure`, `MonthlyCharges`, and `TotalCharges`.
7. Train and evaluate Logistic Regression, Random Forest, and XGBoost classifiers.
8. Use Logistic Regression as the saved model and persist the model, scaler, and feature-column order.

## Repository structure

```text
customer-churn-prediction-study/
├── app/
│   └── app.py
├── data/
│   └── Telco-Customer-Churn.csv
├── models/
│   ├── churn_model.pkl
│   ├── model_columns.pkl
│   └── scaler.pkl
├── notebooks/
│   └── 01_EDA_and_Preprocessing.ipynb
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## Setup

Python 3.10 is recommended. The scikit-learn dependency is pinned to `1.7.2` to match the version used to create the supplied serialized model artifacts.

### 1. Create and activate a virtual environment

**Windows PowerShell:**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS/Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Run the Streamlit app

From the repository root:

```bash
streamlit run app/app.py
```

The app loads the model artifacts from `models/`. Enter a customer profile and select **Predict churn risk** to view the predicted probability and the largest signed model-coefficient contributions.

### 4. Explore or retrain using the notebook

```bash
jupyter notebook notebooks/01_EDA_and_Preprocessing.ipynb
```

Run the notebook cells in order. The notebook uses a relative dataset path and saves the model artifacts to `models/` relative to the repository root.

To execute the notebook from the repository root:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_EDA_and_Preprocessing.ipynb
```

## Model evaluation

The supplied upstream README reports the following comparison results. These values are documented results from the supplied project; rerun the notebook to independently reproduce them in your environment.

| Model | Precision (churn) | Recall (churn) | F1 (churn) | ROC-AUC |
|---|---:|---:|---:|---:|
| Logistic Regression (selected) | 0.65 | 0.55 | Not reported | ~0.84 |
| Random Forest | 0.63 | 0.51 | 0.56 | ~0.83 |
| XGBoost | 0.58 | 0.50 | 0.54 | ~0.82 |

## Important limitations

- The dataset is a public telecom churn dataset and is not a live feed of actual customer accounts.
- A predicted probability is a model estimate, not a certainty or a causal explanation.
- The feature contribution panel uses logistic-regression coefficient contributions in log-odds space. It is not SHAP and should not be interpreted as proof that a feature causes churn.
- The model artifacts were serialized with scikit-learn `1.7.2`; use the pinned version in `requirements.txt` when loading them.
- Check the dataset provider's terms separately from the software license before redistributing the CSV.

## Improvements to explore

- Tune model hyperparameters and compare cross-validation results.
- Address class imbalance using class weights or resampling, with evaluation performed only on training folds.
- Add threshold tuning and a precision-recall curve.
- Add SHAP explanations and batch prediction from CSV.
- Add tests for the preprocessing and inference code.

## License and attribution

The included `LICENSE` file is the MIT license supplied with the upstream project. It contains the original copyright notice and must be retained with copies or substantial portions of the software. The dataset may have separate terms; verify those with its provider.

## Maintainer

[Debaraj Patra](https://github.com/Debaraj-Patra)

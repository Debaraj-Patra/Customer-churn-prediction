"""Streamlit interface for the telecom customer churn classifier.

The feature encoding and scaling below mirror the supplied training notebook:
- categorical fields are one-hot encoded with drop_first=True
- columns are aligned to the saved training-time column order
- the four numeric fields are transformed by the saved StandardScaler
"""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"

@st.cache_resource
def load_artifacts():
    required = [
        MODEL_DIR / "churn_model.pkl",
        MODEL_DIR / "scaler.pkl",
        MODEL_DIR / "model_columns.pkl",
    ]
    missing = [p.name for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing model artifact(s): " + ", ".join(missing)
            + ". Run the notebook to regenerate the model files."
        )
    model = joblib.load(required[0])
    scaler = joblib.load(required[1])
    model_columns = joblib.load(required[2])
    return model, scaler, model_columns


def prepare_features(customer: dict, scaler, model_columns: list[str]) -> pd.DataFrame:
    """Apply the same encoding, ordering and scaling used during training."""
    frame = pd.DataFrame([customer])
    categorical_columns = frame.select_dtypes(include=["object"]).columns.tolist()
    encoded = pd.get_dummies(frame, columns=categorical_columns, drop_first=True)
    encoded = encoded.reindex(columns=model_columns, fill_value=0)

    numeric_columns = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
    encoded[numeric_columns] = encoded[numeric_columns].astype(float)
    encoded.loc[:, numeric_columns] = scaler.transform(encoded[numeric_columns])
    return encoded.astype(float)


def risk_factors(model, features: pd.DataFrame, limit: int = 6) -> pd.DataFrame:
    """Show signed logistic-regression feature contributions in log-odds space."""
    weights = np.asarray(model.coef_).ravel()
    values = features.iloc[0].to_numpy(dtype=float)
    contributions = weights * values
    labels = [name.replace("_", " ").replace("Yes", "Yes") for name in features.columns]
    result = pd.DataFrame({
        "Feature": labels,
        "Contribution": contributions,
    })
    result = result.loc[result["Contribution"].abs().sort_values(ascending=False).index]
    return result.head(limit).sort_values("Contribution")


st.set_page_config(page_title="Customer Churn Prediction", page_icon="📉", layout="wide")
st.title("📉 Telecom Customer Churn Prediction")
st.caption("Educational machine-learning demo using a logistic regression model trained on the Telco Customer Churn dataset.")

try:
    model, scaler, model_columns = load_artifacts()
except Exception as exc:
    st.error(f"Could not load the model artifacts: {exc}")
    st.stop()

with st.form("customer_profile"):
    st.subheader("Customer profile")
    left, right = st.columns(2)

    with left:
        st.markdown("#### Demographics")
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior_citizen = st.selectbox("Senior citizen", [0, 1], format_func=lambda x: "Yes" if x else "No")
        partner = st.selectbox("Has partner?", ["Yes", "No"])
        dependents = st.selectbox("Has dependents?", ["Yes", "No"])
        tenure = st.slider("Tenure (months)", 0, 72, 12)
        st.markdown("#### Billing")
        paperless_billing = st.selectbox("Paperless billing", ["Yes", "No"])
        payment_method = st.selectbox("Payment method", [
            "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
        ])
        monthly_charges = st.number_input("Monthly charges ($)", min_value=0.0, max_value=200.0, value=70.0, step=1.0)
        total_charges = st.number_input("Total charges ($)", min_value=0.0, max_value=20000.0, value=840.0, step=10.0)

    with right:
        st.markdown("#### Services")
        phone_service = st.selectbox("Phone service", ["Yes", "No"])
        multiple_lines = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
        internet_service = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
        online_security = st.selectbox("Online security", ["No", "Yes", "No internet service"])
        online_backup = st.selectbox("Online backup", ["No", "Yes", "No internet service"])
        device_protection = st.selectbox("Device protection", ["No", "Yes", "No internet service"])
        tech_support = st.selectbox("Tech support", ["No", "Yes", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        streaming_movies = st.selectbox("Streaming movies", ["No", "Yes", "No internet service"])
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])

    submitted = st.form_submit_button("Predict churn risk", type="primary", use_container_width=True)

if submitted:
    customer = {
        "gender": gender,
        "SeniorCitizen": int(senior_citizen),
        "Partner": partner,
        "Dependents": dependents,
        "tenure": int(tenure),
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": float(monthly_charges),
        "TotalCharges": float(total_charges),
    }

    try:
        features = prepare_features(customer, scaler, model_columns)
        probability = float(model.predict_proba(features)[0, 1])
        prediction = int(model.predict(features)[0])
        st.divider()
        st.subheader("Prediction")
        metric_col, status_col = st.columns([1, 2])
        with metric_col:
            st.metric("Estimated churn probability", f"{probability:.1%}")
        with status_col:
            if probability >= 0.65:
                st.error("Higher predicted churn risk")
            elif probability >= 0.35:
                st.warning("Moderate predicted churn risk")
            else:
                st.success("Lower predicted churn risk")
            st.progress(probability)
            st.caption("The class prediction uses the model's default decision threshold.")

        st.markdown("#### Factors influencing this prediction")
        factors = risk_factors(model, features)
        factors["Direction"] = np.where(
            factors["Contribution"] > 0,
            "Pushes prediction toward churn",
            "Pushes prediction away from churn",
        )
        st.dataframe(
            factors.assign(Contribution=factors["Contribution"].map(lambda x: f"{x:+.3f}")),
            hide_index=True,
            use_container_width=True,
        )
        st.caption(
            "These are model-coefficient contributions in log-odds space, not causal explanations. "
            "This prediction is an educational estimate, not a guarantee of customer behavior."
        )
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")

st.divider()
st.caption("Maintained by Debaraj Patra. See the README and LICENSE for source attribution and reuse terms.")

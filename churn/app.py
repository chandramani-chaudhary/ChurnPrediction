import streamlit as st
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score

from model import predict_churn

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="centered")

st.title("📉 Customer Churn Prediction")
st.write("Enter customer details below to predict whether they are likely to churn.")


# Train the model once and cache it so it doesn't retrain on every interaction
@st.cache_resource
def load_model():
    return predict_churn()


features, target, x_train, x_test, y_train, y_test, y_pred, scaler, model = load_model()

# ---- Model performance ----
with st.expander("📊 Model Performance on Test Set"):
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Accuracy", f"{accuracy_score(y_test, y_pred):.2%}")
    col2.metric("Precision", f"{precision_score(y_test, y_pred):.2%}")
    col3.metric("Recall", f"{recall_score(y_test, y_pred):.2%}")
    col4.metric("F1 Score", f"{f1_score(y_test, y_pred):.2%}")

st.divider()
st.subheader("Customer Details")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])
    partner = st.selectbox("Partner", ["No", "Yes"])
    dependents = st.selectbox("Dependents", ["No", "Yes"])
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    phone_service = st.selectbox("Phone Service", ["No", "Yes"])
    multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
    internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
    online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])

with col2:
    device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
    tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
    streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
    streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless_billing = st.selectbox("Paperless Billing", ["No", "Yes"])
    payment_method = st.selectbox(
        "Payment Method",
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
    )
    monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=70.0, step=0.5)
    total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0, value=840.0, step=10.0)


binary_map = {"No": 0, "Yes": 1}
gender_map = {"Male": 1, "Female": 0}
internet_dependent_map = {"No": 0, "Yes": 1, "No internet service": 2}
phone_dependent_map = {"No": 0, "Yes": 1, "No phone service": 2}
internet_service_map = {"DSL": 0, "Fiber optic": 1, "No": 2}
contract_map = {"Month-to-month": 0, "One year": 1, "Two year": 2}
payment_map = {
    "Electronic check": 0,
    "Mailed check": 1,
    "Bank transfer (automatic)": 2,
    "Credit card (automatic)": 3,
}

input_dict = {
    "gender": gender_map[gender],
    "SeniorCitizen": binary_map[senior_citizen],
    "Partner": binary_map[partner],
    "Dependents": binary_map[dependents],
    "tenure": tenure,
    "PhoneService": binary_map[phone_service],
    "MultipleLines": phone_dependent_map[multiple_lines],
    "InternetService": internet_service_map[internet_service],
    "OnlineSecurity": internet_dependent_map[online_security],
    "OnlineBackup": internet_dependent_map[online_backup],
    "DeviceProtection": internet_dependent_map[device_protection],
    "TechSupport": internet_dependent_map[tech_support],
    "StreamingTV": internet_dependent_map[streaming_tv],
    "StreamingMovies": internet_dependent_map[streaming_movies],
    "Contract": contract_map[contract],
    "PaperlessBilling": binary_map[paperless_billing],
    "PaymentMethod": payment_map[payment_method],
    "MonthlyCharges": monthly_charges,
    "TotalCharges": total_charges,
}

input_df = pd.DataFrame([input_dict])[features]

st.divider()

if st.button("🔮 Predict Churn", use_container_width=True):
    input_scaled = scaler.transform(input_df)
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    if prediction == 1:
        st.error(f"⚠️ This customer is likely to **churn**. (Probability: {probability:.1%})")
    else:
        st.success(f"✅ This customer is likely to **stay**. (Churn probability: {probability:.1%})")

    st.progress(float(probability))
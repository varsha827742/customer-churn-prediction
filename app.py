import streamlit as st
import pandas as pd
import joblib
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# Load saved model files
model = joblib.load("model/customer_churn_model.pkl")
scaler = joblib.load("model/customer_churn_scaler.pkl")
features = joblib.load("model/customer_churn_features.pkl")
st.sidebar.title("Customer Churn Prediction")

st.sidebar.write("### About the Project")

st.sidebar.write(
    "This project uses Machine Learning "
    "to predict whether a telecom customer "
    "is likely to leave the company."
)

st.sidebar.write("### ML Model")

st.sidebar.info("Balanced Logistic Regression")

st.sidebar.write("### Model Performance")

st.sidebar.write("Accuracy: 74.02%")
st.sidebar.write("Churn Recall: 79%")

# Website heading
st.title("Customer Churn Prediction")

st.write("Predict whether a customer is likely to leave the company.")

st.subheader("Enter Customer Details")
st.write("Provide the customer's information below.")


# Three-column customer input form

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("### Personal Details")

    gender = st.selectbox("Gender", ["Female", "Male"])
    senior_citizen = st.selectbox("Senior Citizen", [0, 1])
    partner = st.selectbox("Partner", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["Yes", "No"])
    tenure = st.number_input("Tenure (Months)", 0, 72, 12)

with col2:
    st.markdown("### Service Details")

    phone_service = st.selectbox("Phone Service", ["Yes", "No"])
    multiple_lines = st.selectbox(
        "Multiple Lines", ["No", "Yes", "No phone service"]
    )
    internet_service = st.selectbox(
        "Internet Service", ["DSL", "Fiber optic", "No"]
    )
    online_security = st.selectbox(
        "Online Security", ["Yes", "No", "No internet service"]
    )
    online_backup = st.selectbox(
        "Online Backup", ["Yes", "No", "No internet service"]
    )
    device_protection = st.selectbox(
        "Device Protection", ["Yes", "No", "No internet service"]
    )
    tech_support = st.selectbox(
        "Tech Support", ["Yes", "No", "No internet service"]
    )
    streaming_tv = st.selectbox(
        "Streaming TV", ["Yes", "No", "No internet service"]
    )
    streaming_movies = st.selectbox(
        "Streaming Movies", ["Yes", "No", "No internet service"]
    )

with col3:
    st.markdown("### Billing Details")

    contract = st.selectbox(
        "Contract", ["Month-to-month", "One year", "Two year"]
    )
    paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
    payment_method = st.selectbox(
        "Payment Method",
        [
            "Bank transfer (automatic)",
            "Credit card (automatic)",
            "Electronic check",
            "Mailed check"
        ]
    )
    monthly_charges = st.number_input(
        "Monthly Charges", min_value=0.0, value=50.0
    )
    total_charges = st.number_input(
        "Total Charges", min_value=0.0, value=500.0
    )





# Create a prediction button

if st.button("Predict Churn"):

    # Collect customer details
    input_data = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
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
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }])

    # Maintain the same categories used during training
    categories = {
        "gender": ["Female", "Male"],
        "Partner": ["No", "Yes"],
        "Dependents": ["No", "Yes"],
        "PhoneService": ["No", "Yes"],
        "MultipleLines": ["No", "No phone service", "Yes"],
        "InternetService": ["DSL", "Fiber optic", "No"],
        "OnlineSecurity": ["No", "No internet service", "Yes"],
        "OnlineBackup": ["No", "No internet service", "Yes"],
        "DeviceProtection": ["No", "No internet service", "Yes"],
        "TechSupport": ["No", "No internet service", "Yes"],
        "StreamingTV": ["No", "No internet service", "Yes"],
        "StreamingMovies": ["No", "No internet service", "Yes"],
        "Contract": ["Month-to-month", "One year", "Two year"],
        "PaperlessBilling": ["No", "Yes"],
        "PaymentMethod": [
            "Bank transfer (automatic)",
            "Credit card (automatic)",
            "Electronic check",
            "Mailed check"
        ]
    }

    for column, values in categories.items():
        input_data[column] = pd.Categorical(
            input_data[column], categories=values
        )

    # Convert categorical data into numerical data
    input_encoded = pd.get_dummies(
        input_data, drop_first=True, dtype=int
    )

    # Match the training columns
    input_encoded = input_encoded.reindex(
        columns=features, fill_value=0
    )

    # Scale the input data
    input_scaled = scaler.transform(input_encoded)

    # Predict customer churn
    prediction = model.predict(input_scaled)[0]
    # Calculate churn probability
    churn_probability = model.predict_proba(input_scaled)[0][1] * 100

    # Display probability
    st.subheader("Prediction Probability")
    st.metric("Churn Probability", f"{churn_probability:.2f}%")
    

    # Display result
    if prediction == 1:
        st.error("⚠️ HIGH CHURN RISK")
        st.write("This customer is likely to leave the company.")
    else:
       st.success("✅ LOW CHURN RISK")
       st.write("This customer is likely to continue with the company.")

    st.progress(int(churn_probability))
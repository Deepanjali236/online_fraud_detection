import streamlit as st
import numpy as np
from train_model import load_and_train_model

# Page config
st.set_page_config(page_title="Online Payment Fraud Detection", page_icon="🛡️")

# Load model (cached)
@st.cache_resource
def get_model():
    return load_and_train_model()

model = get_model()

# -------------------------------
# Default example values (Session State)
# -------------------------------
if "example" not in st.session_state:
    st.session_state.example = {
        "type": "TRANSFER",
        "amount": 0.0,
        "oldbalance": 0.0,
        "newbalance": 0.0
    }

# -------------------------------
# Sidebar: Fraud Patterns + Clickable Examples
# -------------------------------
st.sidebar.subheader("🚨 Common Fraud Patterns (Dataset Insights)")
st.sidebar.markdown("""
- 🔴 **Sudden account draining**
- 🔴 **High-value transactions**
- 🔴 **High-risk transaction types**
- 🔴 **Balance inconsistency**
- 🔴 **Rapid movement of funds**
""")

st.sidebar.subheader("👉 Load Example Fraud Cases")

if st.sidebar.button("🔴 Sudden account draining"):
    st.session_state.example = {
        "type": "TRANSFER",
        "amount": 250000,
        "oldbalance": 250000,
        "newbalance": 0
    }

if st.sidebar.button("🔴 High-value transaction"):
    st.session_state.example = {
        "type": "CASH_OUT",
        "amount": 500000,
        "oldbalance": 600000,
        "newbalance": 100000
    }

if st.sidebar.button("🔴 Balance inconsistency"):
    st.session_state.example = {
        "type": "TRANSFER",
        "amount": 100000,
        "oldbalance": 200000,
        "newbalance": 150000  # incorrect balance
    }

if st.sidebar.button("🔴 Rapid fund movement"):
    st.session_state.example = {
        "type": "TRANSFER",
        "amount": 300000,
        "oldbalance": 300000,
        "newbalance": 0
    }

st.sidebar.info("Major Project: Online Payment Fraud Detection using Machine Learning")

# -------------------------------
# Main UI
# -------------------------------
st.title("🛡️ Online Payment Fraud Detection")
st.markdown("""
This application uses a Machine Learning model (Decision Tree)
to detect fraudulent online transactions.
""")

st.subheader("Enter Transaction Details")

type_options = ["CASH_OUT", "PAYMENT", "CASH_IN", "TRANSFER", "DEBIT"]

type_label = st.selectbox(
    "Transaction Type",
    type_options,
    index=type_options.index(st.session_state.example["type"])
)

amount = st.number_input(
    "Transaction Amount",
    min_value=0.0,
    format="%.2f",
    value=float(st.session_state.example["amount"])
)

oldbalance = st.number_input(
    "Sender Balance Before Transaction",
    min_value=0.0,
    format="%.2f",
    value=float(st.session_state.example["oldbalance"])
)

newbalance = st.number_input(
    "Sender Balance After Transaction",
    min_value=0.0,
    format="%.2f",
    value=float(st.session_state.example["newbalance"])
)

type_mapping = {
    "CASH_OUT": 1,
    "PAYMENT": 2,
    "CASH_IN": 3,
    "TRANSFER": 4,
    "DEBIT": 5
}

type_numeric = type_mapping[type_label]

# -------------------------------
# Prediction Button
# -------------------------------
if st.button("Check for Fraud"):
    features = np.array([[type_numeric, amount, oldbalance, newbalance]])
    prediction = model.predict(features)

    reasons = []

    if newbalance == 0 and amount > 0:
        reasons.append("Sudden account draining (entire balance transferred)")

    if amount > 100000:
        reasons.append("Unusually high transaction amount")

    if type_label in ["TRANSFER", "CASH_OUT"]:
        reasons.append("High-risk transaction type (TRANSFER / CASH_OUT)")

    if abs((oldbalance - amount) - newbalance) > 1:
        reasons.append("Balance inconsistency after transaction")

    if prediction[0] == 1:
        st.error("### FRAUD DETECTED ⚠️")
        if reasons:
            st.subheader("Possible Reasons:")
            for r in reasons:
                st.write(f"- ⚠️ {r}")
    else:
        st.success("### NO FRAUD ✅")
        if reasons:
            st.info("Note: Some risky patterns were observed:")
            for r in reasons:
                st.write(f"- ℹ️ {r}")

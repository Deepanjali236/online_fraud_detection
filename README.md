# Online Payments Fraud Detection 🛡️

This project implements a Machine Learning solution to detect fraudulent online transactions. Using a **Decision Tree Classifier**, the model analyzes transaction patterns (like amount and balance changes) to identify suspicious activity with high accuracy.

## 🚀 Project Features
- **Data Exploration:** Analysis of transaction types (CASH_OUT, TRANSFER, etc.).
- **Fraud Visualization:** Graphical representation of fraud distribution using Plotly.
- **Real-time Prediction:** A web-based interface where users can input transaction details to get an instant risk assessment.

## 📁 Project Structure
```text
online_fraud_detection/
├── data/              # Dataset storage
│   └── onlinefraud.csv
├── src/               # Source code
│   ├── train_model.py # ML training and analysis script
│   └── app.py         # Streamlit web application
├── .gitignore         # Files to ignore in Git
├── requirements.txt   # Required Python libraries
└── README.md          # Project documentation

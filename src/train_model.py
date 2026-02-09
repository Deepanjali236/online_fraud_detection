import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

def load_and_train_model():
    # Load dataset
    data = pd.read_csv("data/onlinefraud.csv")

    # Encode transaction type
    data["type"] = data["type"].map({
        "CASH_OUT": 1,
        "PAYMENT": 2,
        "CASH_IN": 3,
        "TRANSFER": 4,
        "DEBIT": 5
    })

    # Features and target
    X = np.array(data[["type", "amount", "oldbalanceOrg", "newbalanceOrig"]])
    y = np.array(data["isFraud"])

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.10, random_state=42
    )

    # Train model
    model = DecisionTreeClassifier(random_state=42)
    model.fit(X_train, y_train)

    # Evaluate model (check overfitting)
    train_acc = model.score(X_train, y_train)
    test_acc = model.score(X_test, y_test)

    print("Train Accuracy:", train_acc)
    print("Test Accuracy:", test_acc)

    return model

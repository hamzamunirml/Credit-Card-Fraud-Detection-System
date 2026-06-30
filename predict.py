# predict.py
import pandas as pd
import numpy as np
import joblib
import sys


def load_model():
    """Load the trained model and scaler"""
    model = joblib.load("models/best_fraud_detection_model.pkl")
    scaler = joblib.load("models/scaler.pkl")
    return model, scaler


def predict_single(transaction):
    """
    Predict fraud for a single transaction
    transaction: dict with feature values
    """
    model, scaler = load_model()

    # Convert to DataFrame
    df = pd.DataFrame([transaction])

    # Ensure correct column order
    feature_names = model.feature_names_in_
    df = df[feature_names]

    # Scale
    df_scaled = scaler.transform(df)

    # Predict
    prediction = model.predict(df_scaled)[0]
    probability = model.predict_proba(df_scaled)[0]

    return {
        "prediction": "Fraud" if prediction == 1 else "Legitimate",
        "fraud_probability": probability[1],
        "confidence": np.max(probability),
    }


def predict_batch(file_path):
    """Predict fraud for multiple transactions from CSV"""
    model, scaler = load_model()

    # Load data
    df = pd.read_csv(file_path)

    # Prepare features
    feature_names = model.feature_names_in_
    X = df[feature_names]

    # Scale
    X_scaled = scaler.transform(X)

    # Predict
    predictions = model.predict(X_scaled)
    probabilities = model.predict_proba(X_scaled)

    # Add results
    df["Prediction"] = ["Fraud" if p == 1 else "Legitimate" for p in predictions]
    df["Fraud_Probability"] = probabilities[:, 1]
    df["Confidence"] = np.max(probabilities, axis=1)

    return df


if __name__ == "__main__":
    # Example usage
    print("Credit Card Fraud Detection - Prediction Script")
    print("-" * 40)

    if len(sys.argv) > 1:
        file_path = sys.argv[1]
        print(f"Processing file: {file_path}")
        results = predict_batch(file_path)
        print("\nResults:")
        print(results.head())
        results.to_csv("predictions_output.csv", index=False)
        print("\nPredictions saved to 'predictions_output.csv'")
    else:
        print("Usage: python predict.py <csv_file_path>")
        print("\nExample transaction prediction:")

        # Example transaction (use mean values)
        model, scaler = load_model()
        sample_data = {col: 0.0 for col in model.feature_names_in_}
        sample_data["Amount"] = 100.0
        sample_data["Time"] = 50000

        result = predict_single(sample_data)
        print(f"Prediction: {result['prediction']}")
        print(f"Fraud Probability: {result['fraud_probability']:.2%}")
        print(f"Confidence: {result['confidence']:.2%}")

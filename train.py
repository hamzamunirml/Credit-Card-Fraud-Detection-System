# train.py
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
from sklearn.metrics import classification_report, confusion_matrix, f1_score

print("=" * 60)
print("CREDIT CARD FRAUD DETECTION - TRAINING SCRIPT")
print("=" * 60)

# 1. Load Data
print("\n[1] Loading dataset...")
df = pd.read_csv("data/creditcard.csv")
print(f"Dataset shape: {df.shape}")

# 2. Remove duplicates
print("\n[2] Removing duplicates...")
initial_shape = df.shape
df = df.drop_duplicates()
print(f"Removed {initial_shape[0] - df.shape[0]} duplicates")

# 3. Separate features and target
X = df.drop("Class", axis=1)
y = df["Class"]

# 4. Scale features
print("\n[3] Scaling features...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 5. Train-test split
print("\n[4] Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")

# 6. Apply SMOTE
print("\n[5] Applying SMOTE...")
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
print(f"After SMOTE: Train size: {X_train_smote.shape[0]}")

# 7. Train model
print("\n[6] Training Random Forest model...")
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1,
)
model.fit(X_train_smote, y_train_smote)

# 8. Evaluate
print("\n[7] Evaluating model...")
y_pred = model.predict(X_test)
print(f"F1 Score: {f1_score(y_test, y_pred):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Legitimate", "Fraud"]))

# 9. Save model
print("\n[8] Saving model...")
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/best_fraud_detection_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")
print("Models saved successfully!")

print("\n" + "=" * 60)
print("TRAINING COMPLETE!")
print("=" * 60)

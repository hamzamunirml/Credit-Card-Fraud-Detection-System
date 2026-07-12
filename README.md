# 💳 Credit Card Fraud Detection

A machine learning system that detects fraudulent credit card transactions using a Random Forest classifier, achieving 99.94% accuracy on a highly imbalanced dataset.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-RandomForest-orange)
![Accuracy](https://img.shields.io/badge/Accuracy-99.94%25-brightgreen)

---

<img width="1600" height="1169" alt="image" src="https://github.com/user-attachments/assets/d17ab70e-b918-4a29-bc64-f67353d3e8cd" />


## 📌 Overview

This project detects fraudulent transactions in credit card data, a classic imbalanced classification problem where fraud cases represent a tiny fraction of all transactions. A Random Forest model was trained and tuned to achieve high accuracy while maintaining strong recall on the minority (fraud) class.

## 🎯 Problem Statement

Credit card fraud causes significant financial losses. Automatically flagging suspicious transactions in real time helps financial institutions prevent fraud before it completes.

## 🗂️ Dataset

- **Class imbalance:** Fraudulent transactions are a very small percentage of total transactions
- **Features:** PCA-transformed numerical features + transaction amount/time
- **Target:** `Class` (0 = legitimate, 1 = fraud)

## ⚙️ Approach

1. **EDA** — analyzed class imbalance and feature distributions.
2. **Handling Imbalance** — techniques such as class weighting / resampling to prevent the model from ignoring the minority class.
3. **Model Training** — Random Forest Classifier, tuned for optimal performance.
4. **Evaluation** — focused on precision, recall, and F1-score (not just accuracy) given the imbalance, since accuracy alone is misleading on imbalanced data.

## 📊 Results

| Metric | Score |
|---|---|
| Accuracy | 99.94% |
| Precision (fraud class) | 90.91% |
| Recall (fraud class) | 73.68% |

> Fill in precision/recall for the fraud class specifically — these matter more than overall accuracy here.

## 🛠️ Tech Stack

- **Language:** Python
- **ML:** Scikit-learn (Random Forest)
- **Data Handling:** Pandas, NumPy
- **Versioning:** Git LFS (for large dataset file)

## 📁 Project Structure

```
Credit-Card-Fraud-Detection/
├── data/
│   └── creditcard.csv        # tracked via Git LFS
├── notebooks/
│   └── fraud_detection.ipynb
├── models/
│   └── random_forest_model.pkl
├── requirements.txt
├── .gitattributes            # Git LFS config
└── README.md
```

## Live Demo
👉https://credit-card-fraud-detection-system-veoc3sve3tamtrfeqm9uwg.streamlit.app/

## 🚀 How to Run

```bash
git lfs install
git clone https://github.com/hamzamunirml/Credit-Card-Fraud-Detection.git
cd Credit-Card-Fraud-Detection
pip install -r requirements.txt
jupyter notebook notebooks/fraud_detection.ipynb
```

## ⚠️ Known Issues & Fixes

- Resolved a `feature_names_in_` attribute error caused by a scikit-learn version mismatch between training and inference environments — fixed by pinning the scikit-learn version.
- Resolved a Git LFS conflict for the large transaction CSV file by properly configuring `.gitattributes` for LFS tracking.

## 🔮 Future Improvements

- Deploy as a real-time fraud-scoring API (FastAPI)
- Experiment with anomaly detection approaches (Isolation Forest, Autoencoders)
- Add SHAP-based explainability for flagged transactions

## 👤 Author

**Hamza Munir**
BS Artificial Intelligence, KFUEIT
[GitHub](https://github.com/hamzamunirml) | [LinkedIn](https://linkedin.com/in/hamza-munir-8b2159367)

# 🔒 Credit Card Fraud Detection System

A comprehensive machine learning project for detecting fraudulent credit card transactions using advanced classification algorithms.

## 📋 Project Overview

This project implements an end-to-end credit card fraud detection system that can identify potentially fraudulent transactions with high accuracy. The system uses machine learning techniques to analyze transaction patterns and flag suspicious activities in real-time.

### Key Features

- **Advanced ML Models**: Implementation of multiple algorithms including Random Forest, XGBoost, and SVM
- **Imbalanced Data Handling**: SMOTE, Random Under/Over Sampling techniques
- **Interactive Web App**: Streamlit-based interface for real-time predictions
- **Comprehensive EDA**: Detailed exploratory data analysis with visualizations
- **Model Optimization**: Hyperparameter tuning and cross-validation
- **Batch Processing**: Support for bulk transaction analysis via CSV upload

## 🎯 Problem Statement

Credit card fraud is a significant global issue costing billions annually. Traditional rule-based systems often fail to detect sophisticated fraud patterns. This project leverages machine learning to:

- Identify fraudulent transactions with high precision
- Minimize false positives (legitimate transactions flagged as fraud)
- Provide explainable predictions with confidence scores
- Enable real-time fraud detection

## 📊 Dataset

**Source**: [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

- **Total Transactions**: 284,807
- **Features**: 31 (anonymized PCA components + Time + Amount)
- **Class Distribution**:
  - Legitimate: 284,315 (99.83%)
  - Fraud: 492 (0.17%)
- **Target Variable**: Class (0: Legitimate, 1: Fraud)

## 🛠️ Technologies Used

### Core Libraries
- **Python 3.8+**: Primary programming language
- **Pandas & NumPy**: Data manipulation and analysis
- **Scikit-learn**: Machine learning algorithms and preprocessing
- **Imbalanced-learn**: SMOTE for handling imbalanced data
- **XGBoost**: Advanced gradient boosting

### Visualization
- **Matplotlib & Seaborn**: Static visualizations
- **Plotly**: Interactive visualizations

### Deployment
- **Streamlit**: Web application framework
- **Joblib/Pickle**: Model serialization

### Development Tools
- **Git**: Version control
- **Jupyter Notebook**: EDA and prototyping


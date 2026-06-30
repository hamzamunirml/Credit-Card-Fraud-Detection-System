# src/models.py
"""
Machine Learning Models Module for Credit Card Fraud Detection
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report, roc_curve)
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

class FraudDetectionModels:
    """
    Handles training and evaluation of multiple ML models for fraud detection
    """

    def __init__(self):
        """
        Initialize the model trainer with predefined models
        """
        self.models = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Decision Tree': DecisionTreeClassifier(random_state=42),
            'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100),
            'XGBoost': XGBClassifier(random_state=42, eval_metric='logloss'),
            'SVM': SVC(random_state=42, probability=True, kernel='rbf')
        }

        self.trained_models = {}
        self.metrics = {}
        self.best_model = None
        self.best_model_name = None

    def train_model(self, model_name, X_train, y_train):
        """
        Train a specific model

        Parameters:
        -----------
        model_name : str
            Name of the model to train
        X_train : array-like
            Training features
        y_train : array-like
            Training target

        Returns:
        --------
        object: Trained model
        """
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not found! Available: {list(self.models.keys())}")

        model = self.models[model_name]
        model.fit(X_train, y_train)
        self.trained_models[model_name] = model

        print(f"✅ {model_name} trained successfully!")
        return model

    def train_all_models(self, X_train, y_train):
        """
        Train all predefined models

        Parameters:
        -----------
        X_train : array-like
            Training features
        y_train : array-like
            Training target

        Returns:
        --------
        dict: Dictionary of trained models
        """
        print("🔄 Training all models...")
        for model_name in self.models.keys():
            self.train_model(model_name, X_train, y_train)

        print("✅ All models trained successfully!")
        return self.trained_models

    def evaluate_model(self, model_name, X_test, y_test):
        """
        Evaluate a specific model

        Parameters:
        -----------
        model_name : str
            Name of the model to evaluate
        X_test : array-like
            Test features
        y_test : array-like
            Test target

        Returns:
        --------
        dict: Evaluation metrics
        """
        if model_name not in self.trained_models:
            raise ValueError(f"Model '{model_name}' not trained! Train it first.")

        model = self.trained_models[model_name]
        y_pred = model.predict(X_test)

        # Get probabilities if available
        if hasattr(model, "predict_proba"):
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            roc_auc = roc_auc_score(y_test, y_pred_proba)
        else:
            y_pred_proba = None
            roc_auc = None

        # Calculate metrics
        metrics = {
            'Model': model_name,
            'Accuracy': accuracy_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred),
            'Recall': recall_score(y_test, y_pred),
            'F1 Score': f1_score(y_test, y_pred),
            'ROC-AUC': roc_auc
        }

        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)

        # Classification Report
        report = classification_report(y_test, y_pred,
                                       target_names=['Legitimate', 'Fraud'])

        self.metrics[model_name] = metrics

        return metrics, cm, report, y_pred, y_pred_proba

    def evaluate_all_models(self, X_test, y_test):
        """
        Evaluate all trained models

        Parameters:
        -----------
        X_test : array-like
            Test features
        y_test : array-like
            Test target

        Returns:
        --------
        pd.DataFrame: Comparison DataFrame of all models
        """
        print("📊 Evaluating all models...")
        results = []

        for model_name in self.trained_models.keys():
            metrics, cm, report, _, _ = self.evaluate_model(model_name, X_test, y_test)
            results.append(metrics)

        comparison_df = pd.DataFrame(results)
        print("✅ Evaluation complete!")

        # Find best model
        self.best_model_name = comparison_df.loc[
            comparison_df['F1 Score'].idxmax(), 'Model'
        ]
        self.best_model = self.trained_models[self.best_model_name]

        print(f"\n🏆 Best Model: {self.best_model_name}")
        print(f"   F1 Score: {comparison_df.loc[comparison_df['Model'] == self.best_model_name, 'F1 Score'].values[0]:.4f}")

        return comparison_df

    def hyperparameter_tuning(self, model_name, X_train, y_train, param_grid, cv=3):
        """
        Perform hyperparameter tuning using GridSearchCV

        Parameters:
        -----------
        model_name : str
            Name of the model to tune
        X_train : array-like
            Training features
        y_train : array-like
            Training target
        param_grid : dict
            Parameter grid for tuning
        cv : int, default=3
            Number of cross-validation folds

        Returns:
        --------
        object: Best tuned model
        """
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not found!")

        base_model = self.models[model_name]
        grid_search = GridSearchCV(base_model, param_grid, cv=cv,
                                   scoring='f1', n_jobs=-1, verbose=1)
        grid_search.fit(X_train, y_train)

        print(f"✅ Hyperparameter tuning complete for {model_name}")
        print(f"Best Parameters: {grid_search.best_params_}")
        print(f"Best F1 Score: {grid_search.best_score_:.4f}")

        # Update the model
        self.models[model_name] = grid_search.best_estimator_
        self.trained_models[model_name] = grid_search.best_estimator_

        return grid_search.best_estimator_

    def cross_validate(self, model_name, X_train, y_train, cv=5):
        """
        Perform cross-validation for a model

        Parameters:
        -----------
        model_name : str
            Name of the model
        X_train : array-like
            Training features
        y_train : array-like
            Training target
        cv : int, default=5
            Number of folds

        Returns:
        --------
        tuple: (mean_score, std_score, scores)
        """
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not found!")

        model = self.models[model_name]
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='f1')

        print(f"📊 Cross-Validation for {model_name}")
        print(f"Scores: {scores}")
        print(f"Mean F1 Score: {scores.mean():.4f} (±{scores.std():.4f})")

        return scores.mean(), scores.std(), scores

    def get_feature_importance(self, model_name, feature_names):
        """
        Get feature importance for tree-based models

        Parameters:
        -----------
        model_name : str
            Name of the model
        feature_names : list
            List of feature names

        Returns:
        --------
        pd.DataFrame: Feature importance DataFrame
        """
        if model_name not in self.trained_models:
            raise ValueError(f"Model '{model_name}' not trained!")

        model = self.trained_models[model_name]

        # Check if model has feature_importances_ attribute
        if hasattr(model, 'feature_importances_'):
            importance = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importance = np.abs(model.coef_[0])
        else:
            raise ValueError(f"Model '{model_name}' doesn't support feature importance!")

        importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': importance
        }).sort_values('Importance', ascending=False)

        return importance_df

    def save_model(self, model_name, filepath='models/'):
        """
        Save a trained model

        Parameters:
        -----------
        model_name : str
            Name of the model to save
        filepath : str, default='models/'
            Directory to save the model
        """
        if model_name not in self.trained_models:
            raise ValueError(f"Model '{model_name}' not trained!")

        os.makedirs(filepath, exist_ok=True)
        filename = f"{filepath}{model_name.lower().replace(' ', '_')}.pkl"
        joblib.dump(self.trained_models[model_name], filename)
        print(f"✅ Model saved: {filename}")

    def save_best_model(self, filepath='models/best_fraud_detection_model.pkl'):
        """
        Save the best performing model

        Parameters:
        -----------
        filepath : str, default='models/best_fraud_detection_model.pkl'
            Path to save the model
        """
        if self.best_model is None:
            raise ValueError("No best model found! Run evaluate_all_models() first.")

        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self.best_model, filepath)
        print(f"✅ Best model saved: {filepath}")

# Helper function for quick model training
def quick_train(X_train, y_train, X_test, y_test):
    """
    Quick training pipeline for fraud detection

    Parameters:
    -----------
    X_train, y_train : Training data
    X_test, y_test : Testing data

    Returns:
    --------
    tuple: (trained_models, comparison_df, best_model)
    """
    trainer = FraudDetectionModels()

    # Train all models
    trainer.train_all_models(X_train, y_train)

    # Evaluate all models
    comparison_df = trainer.evaluate_all_models(X_test, y_test)

    return trainer.trained_models, comparison_df, trainer.best_model

if __name__ == "__main__":
    # Test the models module
    print("Testing FraudDetectionModels...")

    # Create dummy data
    X_train = np.random.randn(1000, 30)
    y_train = np.random.randint(0, 2, 1000)
    X_test = np.random.randn(200, 30)
    y_test = np.random.randint(0, 2, 200)

    trainer = FraudDetectionModels()
    trainer.train_all_models(X_train, y_train)
    comparison_df = trainer.evaluate_all_models(X_test, y_test)
    print("\n📊 Model Comparison:")
    print(comparison_df)

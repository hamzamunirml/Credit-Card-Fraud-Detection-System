# src/utils.py
"""
Utility Functions for Credit Card Fraud Detection Project
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix, roc_curve, auc
import joblib
import os
from datetime import datetime
import json
from plotly.subplots import make_subplots
import plotly.graph_objects as go
import warnings

warnings.filterwarnings("ignore")


def setup_directories():
    """
    Create necessary directories for the project
    """
    directories = ["data", "notebooks", "src", "app", "models", "screenshots", "logs"]

    for directory in directories:
        os.makedirs(directory, exist_ok=True)

    print("✅ Directory structure created successfully!")


def save_dataframe(df, filename, format="csv"):
    """
    Save a DataFrame to file

    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame to save
    filename : str
        Name of the file
    format : str, default='csv'
        Format to save ('csv', 'pickle', 'excel')
    """
    if format == "csv":
        df.to_csv(f"{filename}.csv", index=False)
    elif format == "pickle":
        df.to_pickle(f"{filename}.pkl")
    elif format == "excel":
        df.to_excel(f"{filename}.xlsx", index=False)
    else:
        raise ValueError(f"Format '{format}' not supported!")

    print(f"✅ Data saved to {filename}.{format}")


def load_dataframe(filename, format="csv"):
    """
    Load a DataFrame from file

    Parameters:
    -----------
    filename : str
        Name of the file
    format : str, default='csv'
        Format to load ('csv', 'pickle', 'excel')

    Returns:
    --------
    pd.DataFrame: Loaded DataFrame
    """
    if format == "csv":
        df = pd.read_csv(f"{filename}.csv")
    elif format == "pickle":
        df = pd.read_pickle(f"{filename}.pkl")
    elif format == "excel":
        df = pd.read_excel(f"{filename}.xlsx")
    else:
        raise ValueError(f"Format '{format}' not supported!")

    print(f"✅ Data loaded from {filename}.{format}")
    return df


def save_metrics(metrics, filename="logs/metrics.json"):
    """
    Save evaluation metrics to JSON file

    Parameters:
    -----------
    metrics : dict
        Metrics to save
    filename : str, default='logs/metrics.json'
        File to save metrics
    """
    os.makedirs(os.path.dirname(filename), exist_ok=True)

    # Convert numpy arrays to lists if present
    for key, value in metrics.items():
        if isinstance(value, np.ndarray):
            metrics[key] = value.tolist()

    with open(filename, "w") as f:
        json.dump(metrics, f, indent=4)

    print(f"✅ Metrics saved to {filename}")


def load_metrics(filename="logs/metrics.json"):
    """
    Load metrics from JSON file

    Parameters:
    -----------
    filename : str, default='logs/metrics.json'
        File to load metrics from

    Returns:
    --------
    dict: Loaded metrics
    """
    with open(filename, "r") as f:
        metrics = json.load(f)

    print(f"✅ Metrics loaded from {filename}")
    return metrics


def plot_confusion_matrix(y_true, y_pred, title="Confusion Matrix", save_path=None):
    """
    Plot and display confusion matrix

    Parameters:
    -----------
    y_true : array-like
        True labels
    y_pred : array-like
        Predicted labels
    title : str, default='Confusion Matrix'
        Title for the plot
    save_path : str, optional
        Path to save the figure
    """
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Legitimate", "Fraud"],
        yticklabels=["Legitimate", "Fraud"],
    )
    plt.title(title, fontsize=14, fontweight="bold")
    plt.ylabel("Actual", fontsize=12)
    plt.xlabel("Predicted", fontsize=12)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"✅ Confusion matrix saved to {save_path}")

    plt.show()
    return plt


def plot_roc_curve(y_true, y_prob, model_name="Model", save_path=None):
    """
    Plot and display ROC curve

    Parameters:
    -----------
    y_true : array-like
        True labels
    y_prob : array-like
        Predicted probabilities
    model_name : str, default='Model'
        Name of the model
    save_path : str, optional
        Path to save the figure
    """
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))
    plt.plot(
        fpr, tpr, color="darkorange", lw=2, label=f"{model_name} (AUC = {roc_auc:.4f})"
    )
    plt.plot(
        [0, 1], [0, 1], color="navy", lw=2, linestyle="--", label="Random Classifier"
    )
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title("ROC Curve", fontsize=14, fontweight="bold")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"✅ ROC curve saved to {save_path}")

    plt.show()
    return plt


def plot_feature_importance(importance_df, top_n=20, save_path=None):
    """
    Plot feature importance

    Parameters:
    -----------
    importance_df : pd.DataFrame
        DataFrame with 'Feature' and 'Importance' columns
    top_n : int, default=20
        Number of top features to display
    save_path : str, optional
        Path to save the figure
    """
    top_features = importance_df.head(top_n)

    plt.figure(figsize=(12, 8))
    plt.barh(top_features["Feature"], top_features["Importance"], color="#3498db")
    plt.xlabel("Importance", fontsize=12)
    plt.title(f"Top {top_n} Feature Importance", fontsize=14, fontweight="bold")
    plt.gca().invert_yaxis()
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"✅ Feature importance plot saved to {save_path}")

    plt.show()
    return plt


def create_interactive_dashboard(df, save_path=None):
    """
    Create interactive dashboard using Plotly

    Parameters:
    -----------
    df : pd.DataFrame
        Data to visualize
    save_path : str, optional
        Path to save the dashboard
    """
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "Class Distribution",
            "Amount Distribution by Class",
            "Time Distribution",
            "Amount vs Time",
        ),
    )

    # Class distribution
    class_counts = df["Class"].value_counts()
    fig.add_trace(
        go.Pie(
            labels=["Legitimate", "Fraud"],
            values=class_counts.values,
            marker=dict(colors=["#2ecc71", "#e74c3c"]),
        ),
        row=1,
        col=1,
    )

    # Amount distribution
    fig.add_trace(
        go.Box(
            x=df["Class"].map({0: "Legitimate", 1: "Fraud"}),
            y=df["Amount"],
            marker_color=["#2ecc71", "#e74c3c"],
        ),
        row=1,
        col=2,
    )

    # Time distribution
    fig.add_trace(
        go.Histogram(x=df["Time"], nbinsx=50, marker_color="#3498db"), row=2, col=1
    )

    # Scatter plot
    fig.add_trace(
        go.Scatter(
            x=df["Time"],
            y=df["Amount"],
            mode="markers",
            marker=dict(
                size=3,
                color=df["Class"],
                colorscale=[[0, "#2ecc71"], [1, "#e74c3c"]],
                showscale=True,
            ),
            text=df["Class"].map({0: "Legitimate", 1: "Fraud"}),
        ),
        row=2,
        col=2,
    )

    fig.update_layout(
        height=800, width=1200, title_text="Fraud Detection Dashboard", showlegend=True
    )

    if save_path:
        fig.write_html(save_path)
        print(f"✅ Dashboard saved to {save_path}")

    fig.show()
    return fig


def log_operation(operation, status="success", details=None):
    """
    Log operations for tracking

    Parameters:
    -----------
    operation : str
        Name of the operation
    status : str, default='success'
        Status of the operation
    details : dict, optional
        Additional details
    """
    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "operation": operation,
        "status": status,
        "details": details,
    }

    log_file = "logs/operations.log"
    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    with open(log_file, "a") as f:
        json.dump(log_entry, f)
        f.write("\n")


def get_model_metrics_summary(metrics_dict):
    """
    Create a summary DataFrame from model metrics

    Parameters:
    -----------
    metrics_dict : dict
        Dictionary of model metrics

    Returns:
    --------
    pd.DataFrame: Summary DataFrame
    """
    summary_df = pd.DataFrame(metrics_dict).T
    summary_df = summary_df.round(4)
    return summary_df


def check_data_quality(df):
    """
    Check the quality of the dataset

    Parameters:
    -----------
    df : pd.DataFrame
        Dataset to check

    Returns:
    --------
    dict: Quality report
    """
    quality_report = {
        "Total Rows": len(df),
        "Total Columns": len(df.columns),
        "Missing Values": df.isnull().sum().sum(),
        "Missing Columns": df.columns[df.isnull().any()].tolist(),
        "Duplicate Rows": df.duplicated().sum(),
        "Data Types": df.dtypes.to_dict(),
        "Unique Values": {col: df[col].nunique() for col in df.columns},
    }

    return quality_report


if __name__ == "__main__":
    # Test utilities
    print("Testing Utilities...")

    # Setup directories
    setup_directories()

    # Create dummy data
    df = pd.DataFrame(
        {
            "Feature1": np.random.randn(100),
            "Feature2": np.random.randn(100),
            "Class": np.random.randint(0, 2, 100),
        }
    )

    # Test quality check
    quality = check_data_quality(df)
    print("\n📊 Data Quality Report:")
    for key, value in quality.items():
        print(f"{key}: {value}")

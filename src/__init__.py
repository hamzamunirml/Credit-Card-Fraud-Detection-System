# src/__init__.py
"""
Credit Card Fraud Detection System - Source Code Package
"""

from .preprocess import DataPreprocessor, quick_preprocess
from .models import FraudDetectionModels, quick_train
from .utils import (
    setup_directories,
    save_dataframe,
    load_dataframe,
    plot_confusion_matrix,
    plot_roc_curve,
    plot_feature_importance,
    create_interactive_dashboard,
    save_metrics,
    load_metrics,
    log_operation,
    check_data_quality,
    get_model_metrics_summary,
)

__all__ = [
    "DataPreprocessor",
    "quick_preprocess",
    "FraudDetectionModels",
    "quick_train",
    "setup_directories",
    "save_dataframe",
    "load_dataframe",
    "plot_confusion_matrix",
    "plot_roc_curve",
    "plot_feature_importance",
    "create_interactive_dashboard",
    "save_metrics",
    "load_metrics",
    "log_operation",
    "check_data_quality",
    "get_model_metrics_summary",
]

__version__ = "1.0.0"

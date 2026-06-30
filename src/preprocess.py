# src/preprocess.py
"""
Data Preprocessing Module for Credit Card Fraud Detection
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import RandomOverSampler
import warnings
warnings.filterwarnings('ignore')

class DataPreprocessor:
    """
    Handles all data preprocessing tasks including:
    - Loading data
    - Cleaning (missing values, duplicates)
    - Feature scaling
    - Handling imbalanced data
    - Train-test split
    """

    def __init__(self, data_path=None):
        """
        Initialize the preprocessor

        Parameters:
        -----------
        data_path : str, optional
            Path to the CSV file
        """
        self.data_path = data_path
        self.df = None
        self.X = None
        self.y = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = None

    def load_data(self, data_path=None):
        """
        Load data from CSV file

        Parameters:
        -----------
        data_path : str, optional
            Path to the CSV file

        Returns:
        --------
        pd.DataFrame: Loaded dataset
        """
        if data_path:
            self.data_path = data_path

        if self.data_path is None:
            raise ValueError("Data path not provided!")

        self.df = pd.read_csv(self.data_path)
        print(f"✅ Data loaded successfully! Shape: {self.df.shape}")
        return self.df

    def clean_data(self):
        """
        Clean the dataset by handling missing values and duplicates

        Returns:
        --------
        pd.DataFrame: Cleaned dataset
        """
        if self.df is None:
            raise ValueError("No data loaded! Please load data first.")

        # Check for missing values
        missing = self.df.isnull().sum()
        if missing.sum() > 0:
            print(f"⚠️ Found {missing.sum()} missing values. Dropping rows with missing values...")
            self.df = self.df.dropna()

        # Check for duplicates
        duplicates = self.df.duplicated().sum()
        if duplicates > 0:
            print(f"⚠️ Found {duplicates} duplicate rows. Removing duplicates...")
            self.df = self.df.drop_duplicates()

        print(f"✅ Data cleaned! New shape: {self.df.shape}")
        return self.df

    def separate_features_target(self, target_col='Class'):
        """
        Separate features and target variable

        Parameters:
        -----------
        target_col : str, default='Class'
            Name of the target column

        Returns:
        --------
        tuple: (X, y) features and target
        """
        if self.df is None:
            raise ValueError("No data loaded! Please load data first.")

        self.X = self.df.drop(target_col, axis=1)
        self.y = self.df[target_col]

        print(f"✅ Features shape: {self.X.shape}")
        print(f"✅ Target shape: {self.y.shape}")
        print(f"📊 Class distribution:\n{self.y.value_counts()}")

        return self.X, self.y

    def scale_features(self):
        """
        Scale the features using StandardScaler

        Returns:
        --------
        np.ndarray: Scaled features
        """
        if self.X is None:
            raise ValueError("Features not separated! Run separate_features_target() first.")

        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(self.X)

        print("✅ Features scaled successfully!")
        return X_scaled

    def split_data(self, test_size=0.2, random_state=42, stratify=True):
        """
        Split data into training and testing sets

        Parameters:
        -----------
        test_size : float, default=0.2
            Proportion of test set
        random_state : int, default=42
            Random seed for reproducibility
        stratify : bool, default=True
            Whether to stratify based on target

        Returns:
        --------
        tuple: (X_train, X_test, y_train, y_test)
        """
        if self.X is None or self.y is None:
            raise ValueError("Features and target not ready! Run separate_features_target() first.")

        # Scale features first if not already done
        if hasattr(self, 'X_scaled'):
            X_data = self.X_scaled
        else:
            X_data = self.scale_features()

        if stratify:
            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
                X_data, self.y, test_size=test_size, random_state=random_state,
                stratify=self.y
            )
        else:
            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
                X_data, self.y, test_size=test_size, random_state=random_state
            )

        print(f"✅ Data split successfully!")
        print(f"Training set: {self.X_train.shape[0]} samples")
        print(f"Testing set: {self.X_test.shape[0]} samples")

        return self.X_train, self.X_test, self.y_train, self.y_test

    def apply_smote(self, random_state=42):
        """
        Apply SMOTE to handle imbalanced data

        Parameters:
        -----------
        random_state : int, default=42
            Random seed for reproducibility

        Returns:
        --------
        tuple: (X_resampled, y_resampled)
        """
        if self.X_train is None or self.y_train is None:
            raise ValueError("Data not split! Run split_data() first.")

        smote = SMOTE(random_state=random_state)
        X_resampled, y_resampled = smote.fit_resample(self.X_train, self.y_train)

        print(f"✅ SMOTE applied successfully!")
        print(f"Original training set: {self.X_train.shape[0]} samples")
        print(f"Resampled training set: {X_resampled.shape[0]} samples")
        print(f"New class distribution:\n{pd.Series(y_resampled).value_counts()}")

        return X_resampled, y_resampled

    def apply_under_sampling(self, random_state=42):
        """
        Apply Random Under Sampling to handle imbalanced data

        Parameters:
        -----------
        random_state : int, default=42
            Random seed for reproducibility

        Returns:
        --------
        tuple: (X_resampled, y_resampled)
        """
        if self.X_train is None or self.y_train is None:
            raise ValueError("Data not split! Run split_data() first.")

        under_sampler = RandomUnderSampler(random_state=random_state)
        X_resampled, y_resampled = under_sampler.fit_resample(self.X_train, self.y_train)

        print(f"✅ Under-sampling applied successfully!")
        print(f"Original training set: {self.X_train.shape[0]} samples")
        print(f"Resampled training set: {X_resampled.shape[0]} samples")
        print(f"New class distribution:\n{pd.Series(y_resampled).value_counts()}")

        return X_resampled, y_resampled

    def apply_over_sampling(self, random_state=42):
        """
        Apply Random Over Sampling to handle imbalanced data

        Parameters:
        -----------
        random_state : int, default=42
            Random seed for reproducibility

        Returns:
        --------
        tuple: (X_resampled, y_resampled)
        """
        if self.X_train is None or self.y_train is None:
            raise ValueError("Data not split! Run split_data() first.")

        over_sampler = RandomOverSampler(random_state=random_state)
        X_resampled, y_resampled = over_sampler.fit_resample(self.X_train, self.y_train)

        print(f"✅ Over-sampling applied successfully!")
        print(f"Original training set: {self.X_train.shape[0]} samples")
        print(f"Resampled training set: {X_resampled.shape[0]} samples")
        print(f"New class distribution:\n{pd.Series(y_resampled).value_counts()}")

        return X_resampled, y_resampled

    def get_data_summary(self):
        """
        Get summary statistics of the dataset

        Returns:
        --------
        dict: Summary statistics
        """
        if self.df is None:
            return "No data loaded!"

        summary = {
            'Total Samples': len(self.df),
            'Total Features': len(self.df.columns) - 1,  # Excluding target
            'Missing Values': self.df.isnull().sum().sum(),
            'Duplicates': self.df.duplicated().sum(),
            'Fraud Cases': self.df['Class'].sum(),
            'Legitimate Cases': len(self.df) - self.df['Class'].sum(),
            'Fraud Percentage': (self.df['Class'].sum() / len(self.df)) * 100
        }

        return summary

# Helper function for quick preprocessing
def quick_preprocess(data_path):
    """
    Quick preprocessing pipeline for the fraud detection dataset

    Parameters:
    -----------
    data_path : str
        Path to the CSV file

    Returns:
    --------
    tuple: (X_train, X_test, y_train, y_test, scaler)
    """
    preprocessor = DataPreprocessor()

    # Load and clean data
    preprocessor.load_data(data_path)
    preprocessor.clean_data()

    # Separate features and target
    preprocessor.separate_features_target()

    # Scale features
    preprocessor.scale_features()

    # Split data
    preprocessor.split_data()

    return (preprocessor.X_train, preprocessor.X_test,
            preprocessor.y_train, preprocessor.y_test,
            preprocessor.scaler)

if __name__ == "__main__":
    # Test the preprocessor
    print("Testing DataPreprocessor...")
    preprocessor = DataPreprocessor()

    # Load data
    preprocessor.load_data('../data/creditcard.csv')

    # Clean data
    preprocessor.clean_data()

    # Get summary
    summary = preprocessor.get_data_summary()
    print("\n📊 Data Summary:")
    for key, value in summary.items():
        print(f"{key}: {value}")
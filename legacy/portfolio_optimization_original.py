"""
LEGACY / EARLY PROTOTYPE — not part of the current pipeline.

This was an early, abandoned attempt at the investor-profiling stage before
the project moved to the modular src/profiling/train_risk_model.py design.
It is kept here for transparency about the project's development history
and is NOT used by any of the current pipeline scripts. It contains at
least one bug (a malformed os.path.exists call) and was never finished.
"""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

def load_and_preprocess_data(user_data):
    """
    Load and preprocess the dataset.
    """
    # Check if the file exists
    if not os.path.exists(user_data.csv):
        raise FileNotFoundError(f"Dataset not found: {user_data}. Please upload the correct file.")
    
    try:
        # Load the dataset
        data = pd.read_csv(user_data)
        print("Columns in dataset:", data.columns.tolist())  # Debug: Print column names
        
        # Check for 'Risk_Profile' column
        if "Risk_Profile" not in data.columns:
            raise ValueError("Column 'Risk_Profile' not found in dataset. Check column names.")
        
        # Inspect the 'Risk_Profile' column
        print("Unique values in 'Risk_Profile':", data["Risk_Profile"].unique())
        
        # Handle missing values
        print("Rows with missing values in 'Risk_Profile':")
        print(data[data["Risk_Profile"].isnull()])  # Debug: Print rows with missing values
        data.dropna(subset=["Risk_Profile"], inplace=True)  # Drop rows with missing values
        
        # Clean column names (remove extra spaces)
        data.columns = data.columns.str.strip()
        
        # Clean 'Risk_Profile' values (remove extra spaces and standardize capitalization)
        data["Risk_Profile"] = data["Risk_Profile"].str.strip().str.capitalize()
        print("Cleaned unique values in 'Risk_Profile':", data["Risk_Profile"].unique())
        
        # Encode categorical variables
        categorical_cols = data.select_dtypes(include=['object', 'category']).columns.tolist()
        data = pd.get_dummies(data, columns=categorical_cols, drop_first=True)
        
        # Encode target variable ('Risk_Profile')
        risk_profile_mapping = {"Balanced": 0, "Conservative": 1, "Aggressive": 2}
        data["Risk_Profile"] = data["Risk_Profile"].map(risk_profile_mapping)
        print("Encoded 'Risk_Profile' values:", data["Risk_Profile"].unique())
        
        # Feature selection
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        X = data[numeric_cols].drop(columns=["Risk_Profile"], errors='ignore')
        y = data["Risk_Profile"]
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        return X_scaled, y, scaler
    
    except Exception as e:
        raise RuntimeError(f"Error processing risk profiling dataset: {e}")
    

def train_model(X_train, y_train):
    """
    Train a Random Forest Classifier.
    """
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_test, y_test):
    """
    Evaluate the trained model.
    """
    y_pred = model.predict(X_test)
    print("Classification Report:")
    print(classification_report(y_test, y_pred))

def main():
    """
    Main function to execute the script.
    """
    # File name
    file_name = "user_data.csv"
    
    # Load and preprocess data
    try:
        X_scaled, y, scaler = load_and_preprocess_data(file_name)
    except Exception as e:
        print(f"Failed to load or preprocess data: {e}")
        return
    
    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Train the model
    print("Training the model...")
    model = train_model(X_train, y_train)
    
    # Evaluate the model
    print("Evaluating the model...")
    evaluate_model(model, X_test, y_test)

if __name__ == "__main__":
    main()

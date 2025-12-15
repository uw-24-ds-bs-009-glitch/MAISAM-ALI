# utils/helpers.py
import pandas as pd
import os
import joblib

def create_project_directories():
    """Creates the necessary project directories (data, models, gui, ml, utils)."""
    directories = ['data', 'models', 'gui', 'ml', 'utils']
    for d in directories:
        os.makedirs(d, exist_ok=True)
    print("Project directories created successfully.")

def load_data(file_path):
    """
    Loads the email dataset from a CSV file.
    
    Args:
        file_path (str): Path to the emails.csv file.
        
    Returns:
        pd.DataFrame or None: The loaded DataFrame or None if an error occurs.
    """
    try:
        df = pd.read_csv(file_path)
        print(f"Data loaded successfully from {file_path}")
        return df
    except FileNotFoundError:
        print(f"Error: Dataset file not found at {file_path}. Please place emails.csv in the data/ folder.")
        return None
    except Exception as e:
        print(f"An error occurred while loading data: {e}")
        return None
        
def save_model(model, vectorizer, filename="phishing_model.pkl", directory="models"):
    """Saves the trained model and vectorizer to a file using joblib."""
    filepath = os.path.join(directory, filename)
    
    # Save a dictionary containing both the model and the vectorizer
    joblib.dump({
        'model': model,
        'vectorizer': vectorizer
    }, filepath)
    
    print(f"\nModel and Vectorizer saved successfully to {filepath}")

def load_model(filename="phishing_model.pkl", directory="models"):
    """Loads the trained model and vectorizer from a file using joblib."""
    filepath = os.path.join(directory, filename)
    if not os.path.exists(filepath):
        print(f"Error: Model file not found at {filepath}. Please run train_model.py first.")
        return None, None
        
    # Load the dictionary
    data = joblib.load(filepath)
    print(f"Model and Vectorizer loaded successfully from {filepath}")
    return data['model'], data['vectorizer']
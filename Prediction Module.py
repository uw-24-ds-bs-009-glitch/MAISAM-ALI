# ml/predict.py
from utils.helpers import load_model
from ml.preprocess import preprocess_text
import numpy as np

# Load the model and vectorizer once when the module is imported
MODEL, VECTORIZER = load_model()

def predict_email_class(raw_email_text):
    """
    Predicts if an email is Phishing or Legitimate.
    
    Args:
        raw_email_text (str): The raw text of the email to classify.
        
    Returns:
        tuple: (prediction_label (str), confidence_percentage (float))
               Returns ('Error', 0.0) if the model is not loaded.
    """
    if MODEL is None or VECTORIZER is None:
        return 'Error: Model not loaded. Please run train_model.py first.', 0.0

    # 1. Preprocess the input text
    processed_text = preprocess_text(raw_email_text)
    
    if not processed_text:
        return 'Error: Empty or unprocessable input.', 0.0
        
    # 2. Vectorize the processed text
    # The vectorizer expects a list of texts
    try:
        email_vectorized = VECTORIZER.transform([processed_text])
    except ValueError as e:
        # This handles cases where the input is completely filtered out
        print(f"Vectorization error: {e}. Check input content.")
        return 'Error: Cannot vectorize input (too short/filtered).', 0.0
        
    # 3. Predict probability (for confidence)
    # The predict_proba method returns probabilities for all classes (0 and 1)
    # We are interested in the probability of class 1 (phishing)
    try:
        # LogisticRegression's predict_proba works on sparse matrix
        prediction_proba = MODEL.predict_proba(email_vectorized)[0]
    except AttributeError:
        # Fallback for models that only have predict (e.g., if a different model was saved)
        prediction = MODEL.predict(email_vectorized)[0]
        confidence = 1.0 # Cannot determine confidence without proba
        if prediction == 1:
            label = 'PHISHING'
        else:
            label = 'LEGITIMATE'
        return label, confidence * 100.0

    # Class 1 (Phishing) probability is at index 1
    phishing_proba = prediction_proba[1]
    
    # 4. Determine label and confidence
    if phishing_proba >= 0.5:
        label = 'PHISHING'
        confidence = phishing_proba
    else:
        label = 'LEGITIMATE'
        # Confidence for the 'LEGITIMATE' label is 1 - phishing_proba
        confidence = 1.0 - phishing_proba
        
    confidence_percentage = confidence * 100.0
        
    return label, confidence_percentage
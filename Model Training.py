# ml/train_model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam

from utils.helpers import load_data, save_model
from ml.preprocess import apply_preprocessing

# --- Hyperparameters ---
TEST_SIZE = 0.2
RANDOM_STATE = 42
NN_EPOCHS = 10
NN_BATCH_SIZE = 32

def create_nn_model(input_dim):
    """Creates a simple Sequential Neural Network model."""
    model = Sequential([
        Dense(128, activation='relu', input_shape=(input_dim,)),
        Dropout(0.5),
        Dense(64, activation='relu'),
        Dropout(0.5),
        Dense(1, activation='sigmoid') # Binary classification output
    ])
    model.compile(optimizer=Adam(learning_rate=0.001), 
                  loss='binary_crossentropy', 
                  metrics=['accuracy'])
    return model

def evaluate_model(y_test, y_pred, model_name):
    """Prints and returns evaluation metrics."""
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    print(f"\n--- {model_name} Evaluation ---")
    print(f"Accuracy: {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall: {rec:.4f}")
    print(f"F1-Score: {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    return acc, prec, rec, f1

def train_and_evaluate(df):
    """
    Main function to orchestrate the training and evaluation process.
    """
    if df is None or df.empty or 'Text' not in df.columns or 'Label' not in df.columns:
        print("Training aborted: Data is invalid or missing 'Text'/'Label' columns.")
        return

    # 1. Preprocessing
    df['Processed_Text'] = apply_preprocessing(df['Text'])

    # 2. Prepare Data and Target
    X = df['Processed_Text']
    
    # Map 'phishing' to 1 and 'legitimate' to 0
    y = df['Label'].map({'phishing': 1, 'legitimate': 0}) 

    # 3. Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, 
                                                        random_state=RANDOM_STATE, stratify=y)
    
    # 4. Feature Extraction: TF-IDF Vectorizer
    print("\nStarting TF-IDF Vectorization...")
    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_vectorized = vectorizer.fit_transform(X_train)
    X_test_vectorized = vectorizer.transform(X_test)
    print(f"TF-IDF Vectorization complete. Feature dimension: {X_train_vectorized.shape[1]}")

    # --- Training Traditional ML Models ---
    
    # 5a. Logistic Regression
    lr_model = LogisticRegression(random_state=RANDOM_STATE, solver='liblinear')
    print("\n--- Training Logistic Regression ---")
    lr_model.fit(X_train_vectorized, y_train)
    y_pred_lr = lr_model.predict(X_test_vectorized)
    evaluate_model(y_test, y_pred_lr, "Logistic Regression")

    # 5b. Naive Bayes
    nb_model = MultinomialNB()
    print("\n--- Training Naive Bayes ---")
    nb_model.fit(X_train_vectorized, y_train)
    y_pred_nb = nb_model.predict(X_test_vectorized)
    evaluate_model(y_test, y_pred_nb, "Naive Bayes")
    
    # --- Training Neural Network (TensorFlow) ---
    
    # Convert sparse matrix to dense array for Keras
    X_train_dense = X_train_vectorized.toarray()
    X_test_dense = X_test_vectorized.toarray()
    
    # 5c. Neural Network
    input_dim = X_train_dense.shape[1]
    nn_model = create_nn_model(input_dim)
    print("\n--- Training Neural Network (Keras) ---")
    
    # Use validation split to monitor overfitting
    nn_model.fit(X_train_dense, y_train, 
                 epochs=NN_EPOCHS, 
                 batch_size=NN_BATCH_SIZE, 
                 validation_split=0.1, 
                 verbose=0) # Set to 1 for detailed epoch output

    # Prediction
    y_pred_proba_nn = nn_model.predict(X_test_dense)
    y_pred_nn = (y_pred_proba_nn > 0.5).astype("int32")
    evaluate_model(y_test, y_pred_nn, "Neural Network (Keras)")
    
    # --- Model Selection and Saving ---
    # We choose the Logistic Regression model for its speed and often high performance 
    # on sparse text data, and save the model and the vectorizer.
    
    print("\nSelecting **Logistic Regression** as the final model for deployment.")
    save_model(lr_model, vectorizer, filename="phishing_model.pkl")

if __name__ == '__main__':
    # Define the path to the dataset
    data_path = 'data/emails.csv'
    
    # Create the necessary directories before running
    from utils.helpers import create_project_directories
    create_project_directories()
    
    # Load data and run the training pipeline
    dataset = load_data(data_path)
    if dataset is not None:
        train_and_evaluate(dataset)
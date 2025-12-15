# ml/preprocess.py
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import re
import joblib

# Ensure necessary NLTK data is downloaded (run these once)
try:
    nltk.data.find('corpora/wordnet')
    nltk.data.find('corpora/stopwords')
    nltk.data.find('tokenizers/punkt')
except nltk.downloader.DownloadError:
    print("Downloading NLTK data...")
    nltk.download('wordnet')
    nltk.download('stopwords')
    nltk.download('punkt')
    
# Initialize NLTK tools
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    """
    Performs comprehensive text preprocessing:
    1. Lowercasing
    2. Removal of non-word characters (except spaces)
    3. Tokenization
    4. Stopword removal
    5. Lemmatization
    
    Args:
        text (str): The raw email text.
        
    Returns:
        str: The cleaned, processed text ready for vectorization.
    """
    if not isinstance(text, str):
        return ""

    # 1. Lowercasing and removing special characters
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text) # Keep only letters and spaces

    # 3. Tokenization (implicit via splitting)
    tokens = text.split()
    
    cleaned_tokens = []
    for token in tokens:
        # 4. Stopword removal
        if token not in stop_words:
            # 5. Lemmatization
            lemma = lemmatizer.lemmatize(token)
            cleaned_tokens.append(lemma)
            
    return ' '.join(cleaned_tokens)

def apply_preprocessing(data_series):
    """Applies the preprocessing function to a pandas Series of texts."""
    print("Starting text preprocessing...")
    processed_series = data_series.apply(preprocess_text)
    print("Text preprocessing complete.")
    return processed_series
# Preprocessing utilities for ML model

import re
import string

def clean_text(text):
    """Clean transcript text for ML processing."""
    if not text:
        return ""
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+', '', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

def tokenize(text):
    """Simple tokenization."""
    return text.split()

def remove_punctuation(text):
    """Remove punctuation from text."""
    return text.translate(str.maketrans('', '', string.punctuation))

def preprocess_pipeline(text):
    """Full preprocessing pipeline."""
    text = clean_text(text)
    text = remove_punctuation(text)
    return text

def preprocess(text):
    """
    Preprocess text for ML model.
    
    Args:
        text (str): Raw text
        
    Returns:
        str: Preprocessed text
    """
    return preprocess_pipeline(text)
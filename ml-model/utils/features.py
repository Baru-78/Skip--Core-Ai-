# Feature extraction utilities for ML model

import numpy as np
from collections import Counter

def extract_ngrams(text, n=2):
    """Extract n-grams from text."""
    words = text.split()
    return [' '.join(words[i:i+n]) for i in range(len(words)-n+1)]

def word_count(text):
    """Count words in text."""
    return len(text.split())

def has_sponsor_keywords(text):
    """Check for sponsor-related keywords."""
    keywords = [
        'sponsored', 'brought to you by', 'paid partnership',
        'check out', 'use code', 'affiliate', 'thanks to'
    ]
    text_lower = text.lower()
    return any(kw in text_lower for kw in keywords)

def extract_features(text):
    """Extract all features from text."""
    return {
        'word_count': word_count(text),
        'has_sponsor_keywords': has_sponsor_keywords(text),
        'char_count': len(text),
    }

def get_feature_vector(text):
    """Get feature vector for model input."""
    features = extract_features(text)
    return np.array([
        features['word_count'],
        features['char_count'],
        1 if features['has_sponsor_keywords'] else 0
    ])

def extract_pattern_features(text):
    """
    Extract pattern-based features from text.
    
    Args:
        text (str): Input text
        
    Returns:
        dict: Feature dictionary
    """
    return extract_features(text)
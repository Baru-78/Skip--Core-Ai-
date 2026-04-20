#!/usr/bin/env python3
# ─────────────────────────────────────────────────────────────────
# Inference Script - Load and test trained models
# ─────────────────────────────────────────────────────────────────

import pickle
import os
import sys
import pandas as pd
from pathlib import Path

# Add ml-model to path for utilities
ml_model_dir = os.path.join(os.path.dirname(__file__), '..', 'ml-model')
sys.path.insert(0, ml_model_dir)

from utils.preprocess import preprocess
from utils.features import extract_pattern_features
from scipy.sparse import hstack


class CaptionClassifier:
    """Load and use the trained caption classification model."""
    
    def __init__(self, model_path, vectorizer_path):
        """
        Initialize classifier with pre-trained model and vectorizer.
        
        Args:
            model_path (str): Path to model.pkl
            vectorizer_path (str): Path to vectorizer.pkl
        """
        print(f"Loading model from {model_path}...")
        with open(model_path, 'rb') as f:
            self.model = pickle.load(f)
        
        print(f"Loading vectorizer from {vectorizer_path}...")
        with open(vectorizer_path, 'rb') as f:
            self.vectorizer = pickle.load(f)
        
        print("✅ Models loaded successfully!\n")
    
    def predict(self, text):
        """
        Predict label for given text.
        
        Args:
            text (str): Input text to classify
            
        Returns:
            dict: {
                'text': original text,
                'label': predicted label,
                'confidence': confidence score (0-1),
                'probabilities': dict of all class probabilities
            }
        """
        # Preprocess
        processed_text = preprocess(text)
        
        # Extract TF-IDF features
        tfidf_features = self.vectorizer.transform([processed_text])
        
        # Extract pattern features
        pattern_dict = extract_pattern_features(processed_text)
        pattern_features = pd.DataFrame([pattern_dict]).astype(float).values
        
        # Combine features
        combined_features = hstack([tfidf_features, pattern_features])
        
        # Predict
        prediction = self.model.predict(combined_features)[0]
        probabilities = self.model.predict_proba(combined_features)[0]
        
        # Build confidence dict
        confidence_dict = {
            label: float(prob)
            for label, prob in zip(self.model.classes_, probabilities)
        }
        
        # Get confidence for predicted label
        confidence = confidence_dict[prediction]
        
        return {
            'text': text,
            'label': prediction,
            'confidence': confidence,
            'probabilities': confidence_dict
        }
    
    def predict_batch(self, texts):
        """
        Predict labels for multiple texts.
        
        Args:
            texts (list): List of text strings
            
        Returns:
            list: List of prediction dicts
        """
        results = []
        for text in texts:
            results.append(self.predict(text))
        return results


# ─────────────────────────────────────────────────────────────────
# Main - Test the classifier
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Paths
    model_dir = os.path.join(os.path.dirname(__file__), 'model')
    model_path = os.path.join(model_dir, 'model.pkl')
    vectorizer_path = os.path.join(model_dir, 'vectorizer.pkl')
    
    # Initialize classifier
    print("=" * 70)
    print("🎥 YouTube Caption Classifier - Inference Test")
    print("=" * 70 + "\n")
    
    classifier = CaptionClassifier(model_path, vectorizer_path)
    
    # Test cases
    test_captions = [
        "thanks for watching and subscribe to the channel",
        "this video is sponsored by nordvpn use code save20",
        "alright guys let me show you how to build this app",
        "welcome back to the channel what is up everyone",
        "shout out to our sponsor brilliant dot org",
        "in this tutorial we will learn about javascript promises",
        "thanks so much for all the support and love",
        "yo what is good everybody",
    ]
    
    print("Testing predictions on sample captions:\n")
    print("─" * 70)
    
    for caption in test_captions:
        result = classifier.predict(caption)
        
        print(f"\n📝 Caption: \"{caption}\"")
        print(f"   Label: {result['label'].upper()}")
        print(f"   Confidence: {result['confidence']:.2%}")
        print(f"   Probabilities:")
        for label, prob in sorted(result['probabilities'].items(), key=lambda x: x[1], reverse=True):
            bar = "█" * int(prob * 20)
            print(f"      {label:10} {prob:6.2%} {bar}")
    
    print("\n" + "─" * 70)
    print("\n✅ Inference test complete!")
    print("=" * 70)

import os
import pickle
import pandas as pd
import numpy as np

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.metrics import classification_report, accuracy_score

def evaluate():
    print("🚀 Initiating Deep Learning Evaluation Sequence...")
    
    # 1. Load Models
    model_dir = os.path.join("backend", "model")
    
    print("📦 Loading models from disk...")
    model = load_model(os.path.join(model_dir, "dl_model.h5"))
    
    with open(os.path.join(model_dir, "tokenizer.pkl"), "rb") as f:
        tokenizer = pickle.load(f)
        
    with open(os.path.join(model_dir, "label_encoder_dl.pkl"), "rb") as f:
        label_encoder = pickle.load(f)

    # 2. Load Data
    dataset_path = os.path.join("ml-model", "dataset", "dataset.csv")
    df = pd.read_csv(dataset_path)
    texts = df['text'].astype(str).tolist()
    y_true_labels = df['label'].astype(str).tolist()

    # 3. Preprocess
    sequences = tokenizer.texts_to_sequences(texts)
    X = pad_sequences(sequences, maxlen=100, padding='post', truncating='post')

    # 4. Predict
    print("🧠 Propagating forward over LSTM memory sequences...")
    y_pred_probs = model.predict(X, verbose=0)
    y_pred_idx = np.argmax(y_pred_probs, axis=1)

    # 5. Decode
    y_pred_labels = label_encoder.inverse_transform(y_pred_idx)

    # 6. Evaluate
    print("\n==================================")
    print("    LSTM DL MODEL PERFORMANCE     ")
    print("==================================\n")
    print(f"Overall Accuracy: {accuracy_score(y_true_labels, y_pred_labels) * 100:.2f}%\n")
    print("Detailed Classification Report:")
    print(classification_report(y_true_labels, y_pred_labels))

if __name__ == "__main__":
    evaluate()

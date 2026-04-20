import os
import pickle
import pandas as pd
import numpy as np

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Reduce tf noise
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical

def main():
    print("🚀 Initiating Deep Learning Subsystem Module...")

    # Set up paths relative to current directory
    # Expecting execution from youtube-skipper/dl-model
    DATASET_PATH = os.path.join("..", "ml-model", "dataset", "dataset.csv")

    if not os.path.exists(DATASET_PATH):
        # Fallback if executed from root
        DATASET_PATH = os.path.join("ml-model", "dataset", "dataset.csv")

    print(f"📖 Loading dataset from {DATASET_PATH}...")
    try:
        df = pd.read_csv(DATASET_PATH)
    except FileNotFoundError:
        print(f"❌ Could not find dataset at {DATASET_PATH}")
        return
        
    texts = df['text'].astype(str).tolist()
    labels = df['label'].tolist()

    print(f"📊 Extracted {len(texts)} samples.")

    # Convert textual labels to categorical (one-hot encoding)
    label_encoder = LabelEncoder()
    integer_encoded_labels = label_encoder.fit_transform(labels)
    # The categories are exactly 4: content, intro, outro, sponsor
    num_classes = len(label_encoder.classes_)
    y = to_categorical(integer_encoded_labels, num_classes=num_classes)

    print(f"🏷️ Detected {num_classes} classes: {list(label_encoder.classes_)}")

    # Initialize Tokenizer explicitly mapped
    VOCAB_SIZE = 10000
    MAX_LEN = 100
    
    print(f"🧩 Tokenizing text (Vocab={VOCAB_SIZE}, MaxLen={MAX_LEN})...")
    tokenizer = Tokenizer(num_words=VOCAB_SIZE, oov_token="<OOV>")
    tokenizer.fit_on_texts(texts)

    sequences = tokenizer.texts_to_sequences(texts)
    X = pad_sequences(sequences, maxlen=MAX_LEN, padding='post', truncating='post')

    print("🧠 Constructing the LSTM Stack Memory architecture...")
    model = Sequential([
        Embedding(input_dim=VOCAB_SIZE, output_dim=128),
        LSTM(64, return_sequences=False),
        Dropout(0.3),
        Dense(32, activation='relu'),
        Dense(num_classes, activation='softmax')
    ])

    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

    model.summary()

    # Train model
    print("⚙️ Executing deep neural training loops (5 Epochs)...")
    model.fit(X, y, epochs=5, batch_size=32, validation_split=0.2)

    # Save outputs
    print("💾 Persisting weights and tokenizer packages...")
    model.save("dl_model.h5")
    
    with open("tokenizer.pkl", "wb") as handle:
        pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)

    with open("label_encoder_dl.pkl", "wb") as handle:
        pickle.dump(label_encoder, handle, protocol=pickle.HIGHEST_PROTOCOL)
        
    print("✅ Complete! System generated `dl_model.h5` and `tokenizer.pkl` natively in `dl-model/`.")

if __name__ == "__main__":
    main()

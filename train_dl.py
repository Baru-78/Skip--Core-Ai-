"""
Deep Learning Training Script (train_dl.py)
"""
import os
import pickle
import pandas as pd
import numpy as np

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Embedding, LSTM, Dense, Dropout, Bidirectional, SpatialDropout1D, Attention, GlobalAveragePooling1D
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

def train_dl_model():
    print("🚀 Starting DL Training Pipeline...")
    
    # 1. Load dataset
    dataset_path = os.path.join("ml-model", "dataset", "dataset.csv")
    if not os.path.exists(dataset_path):
        print(f"❌ Error: Dataset not found at {dataset_path}")
        return
        
    print(f"📖 Loading dataset from {dataset_path}")
    df = pd.read_csv(dataset_path)

    # 2. Preprocess (no heavy cleaning, just str)
    texts = df['text'].astype(str).tolist()
    labels = df['label'].astype(str).tolist()

    # 3. Encode labels
    label_encoder = LabelEncoder()
    integer_labels = label_encoder.fit_transform(labels)
    num_classes = len(label_encoder.classes_)
    y = to_categorical(integer_labels, num_classes=num_classes)
    print(f"🏷️ Labels encoded: {list(label_encoder.classes_)}")

    # 4. Tokenization
    vocab_size = 10000
    tokenizer = Tokenizer(num_words=vocab_size, oov_token="<OOV>")
    tokenizer.fit_on_texts(texts)

    # 5. Convert to sequences and pad
    max_len = 100
    sequences = tokenizer.texts_to_sequences(texts)
    X = pad_sequences(sequences, maxlen=max_len, padding='post', truncating='post')

    # 8. Split data (80/20)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 6. Build Functional LSTM + Attention Architecture
    print("🧠 Building Advanced Bidirectional LSTM Architecture with Native Attention...")
    from tensorflow.keras.models import Model
    from tensorflow.keras.layers import Input, Attention, GlobalAveragePooling1D

    inputs = Input(shape=(max_len,))
    x = Embedding(input_dim=vocab_size, output_dim=128, input_length=max_len)(inputs)
    x = SpatialDropout1D(0.2)(x)
    x = Bidirectional(LSTM(128, return_sequences=True))(x)
    x = Dropout(0.3)(x)
    
    # Notice `return_sequences=True` so we have the full 100-step vector array
    lstm_out = Bidirectional(LSTM(64, return_sequences=True))(x)

    # Apply Self-Attention Mechanism across the sequence
    attention_out = Attention()([lstm_out, lstm_out])
    
    # Condense the focused attention vectors into a 1D mapping
    x = GlobalAveragePooling1D()(attention_out)

    x = Dense(64, activation='relu')(x)
    x = Dropout(0.3)(x)
    outputs = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs=inputs, outputs=outputs)

    # 7. Compile
    custom_adam = Adam(learning_rate=0.001)
    model.compile(loss='categorical_crossentropy', optimizer=custom_adam, metrics=['accuracy'])
    model.summary()

    # 9. Train with Advanced Callbacks
    early_stop = EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=2, min_lr=0.0001)
    
    print("⚙️ Training the model (Tracking advanced metrics)...")
    model.fit(
        X_train, y_train, 
        validation_data=(X_test, y_test), 
        epochs=20, 
        batch_size=64, 
        callbacks=[early_stop, reduce_lr]
    )

    # 10. Evaluate
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"✅ Test Accuracy: {accuracy * 100:.2f}%")

    # 11. Save artifacts
    model_dir = os.path.join("backend", "model")
    os.makedirs(model_dir, exist_ok=True)
    
    model_path = os.path.join(model_dir, "dl_model.h5")
    tokenizer_path = os.path.join(model_dir, "tokenizer.pkl")
    encoder_path = os.path.join(model_dir, "label_encoder_dl.pkl")

    model.save(model_path)
    with open(tokenizer_path, "wb") as f:
        pickle.dump(tokenizer, f)
    with open(encoder_path, "wb") as f:
        pickle.dump(label_encoder, f)

    print(f"💾 Saved DL model to {model_path}")
    print(f"💾 Saved Tokenizer to {tokenizer_path}")
    print(f"💾 Saved LabelEncoder to {encoder_path}")

if __name__ == "__main__":
    train_dl_model()

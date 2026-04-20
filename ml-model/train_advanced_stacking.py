"""
Advanced Stacking: Meta-Learner on Top of Voting Ensemble
==========================================================

Stack voting ensemble predictions to get even higher accuracy
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.calibration import CalibratedClassifierCV
import pickle
import os
import random
import string
import sys
from sklearn.metrics import classification_report

sys.path.insert(0, os.path.dirname(__file__))
from utils.preprocess import preprocess
from utils.features import extract_pattern_features

print("=" * 80)
print("ADVANCED STACKING: Voting Ensemble + Gradient Boosting Meta-Learner")
print("=" * 80)

# =====================================================================
# 1. LOAD AND PREPARE
# =====================================================================

print("\n[1/4] Loading and preparing data...")

# Use absolute path for dataset
script_dir = os.path.dirname(os.path.abspath(__file__))
dataset_path = os.path.join(script_dir, 'dataset', 'dataset.csv')
df = pd.read_csv(dataset_path)
df = df.drop_duplicates(subset=['text']).reset_index(drop=True)

min_class_size = df['label'].value_counts().min()
balanced_dfs = []
for label in df['label'].unique():
    class_df = df[df['label'] == label]
    balanced_dfs.append(class_df.sample(n=min_class_size, random_state=42))

df = pd.concat(balanced_dfs, ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

df['text_clean'] = df['text'].apply(preprocess)

# Features
vectorizer = TfidfVectorizer(
    max_features=750,
    ngram_range=(1, 2),
    max_df=0.88,
    min_df=2,
    lowercase=True,
    stop_words='english'
)

X_tfidf = vectorizer.fit_transform(df['text_clean']).toarray()
X_pattern = np.array([extract_pattern_features(t) for t in df['text_clean']])
if isinstance(X_pattern[0], dict):
    X_pattern = np.array([list(d.values()) for d in X_pattern])

X = np.hstack([X_tfidf, X_pattern])
y = df['label'].values
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

print("  Data prepared: %d train, %d test" % (len(X_train), len(X_test)))

# =====================================================================
# 2. BUILD BASE VOTING ENSEMBLE
# =====================================================================

print("\n[2/4] Training base learners...")

nb = MultinomialNB(alpha=3.0)
lr = LogisticRegression(C=0.05, max_iter=2000, random_state=42, 
                        class_weight='balanced', solver='lbfgs')
svm = CalibratedClassifierCV(
    LinearSVC(C=0.05, max_iter=2000, random_state=42, 
              class_weight='balanced'),
    method='sigmoid', cv=5
)
rf = RandomForestClassifier(
    n_estimators=100, max_depth=15, min_samples_split=10,
    min_samples_leaf=5, random_state=42, class_weight='balanced', n_jobs=-1
)

nb.fit(X_train, y_train)
lr.fit(X_train, y_train)
svm.fit(X_train, y_train)
rf.fit(X_train, y_train)

print("  NB:  %.1f%%" % (nb.score(X_test, y_test) * 100))
print("  LR:  %.1f%%" % (lr.score(X_test, y_test) * 100))
print("  SVM: %.1f%%" % (svm.score(X_test, y_test) * 100))
print("  RF:  %.1f%%" % (rf.score(X_test, y_test) * 100))

# =====================================================================
# 3. CREATE META-FEATURES (STACKING)
# =====================================================================

print("\n[3/4] Creating meta-features via stacking...")

# Get soft probabilities from all base learners
nb_train_proba = nb.predict_proba(X_train)
lr_train_proba = lr.predict_proba(X_train)
svm_train_proba = svm.predict_proba(X_train)
rf_train_proba = rf.predict_proba(X_train)

# Stack: create 16-dim meta-features (4 learners x 4 classes)
X_train_meta = np.hstack([nb_train_proba, lr_train_proba, svm_train_proba, rf_train_proba])

nb_test_proba = nb.predict_proba(X_test)
lr_test_proba = lr.predict_proba(X_test)
svm_test_proba = svm.predict_proba(X_test)
rf_test_proba = rf.predict_proba(X_test)

X_test_meta = np.hstack([nb_test_proba, lr_test_proba, svm_test_proba, rf_test_proba])

print("  Meta-feature dimension: %d" % X_train_meta.shape[1])

# =====================================================================
# 4. TRAIN META-LEARNER (Gradient Boosting for final ensemble)
# =====================================================================

print("\n[4/4] Training meta-learner...")

# Use Gradient Boosting as meta-learner (more powerful than LR)
meta_learner = GradientBoostingClassifier(
    n_estimators=50,
    learning_rate=0.1,
    max_depth=5,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    subsample=0.8
)

meta_learner.fit(X_train_meta, y_train)

# Test meta-learner
meta_train_acc = meta_learner.score(X_train_meta, y_train)
meta_test_acc = meta_learner.score(X_test_meta, y_test)

print("  Meta-Learner (Gradient Boosting):")
print("    Train accuracy: %.1f%%" % (meta_train_acc * 100))
print("    Test accuracy:  %.1f%%" % (meta_test_acc * 100))

# =====================================================================
# GIBBERISH ROBUSTNESS TEST
# =====================================================================

print("\n  Gibberish robustness test...")

def gen_gibberish(n=200):
    samples = []
    for _ in range(n):
        words = [''.join(random.choices(string.ascii_lowercase, k=random.randint(2, 8))) 
                 for _ in range(10)]
        samples.append(' '.join(words))
    return samples

gibberish = gen_gibberish(n=200)
gibberish_clean = [preprocess(t) for t in gibberish]
X_gibberish_tfidf = vectorizer.transform(gibberish_clean).toarray()
X_gibberish_pattern = np.array([extract_pattern_features(t) for t in gibberish_clean])
if isinstance(X_gibberish_pattern[0], dict):
    X_gibberish_pattern = np.array([list(d.values()) for d in X_gibberish_pattern])
X_gibberish = np.hstack([X_gibberish_tfidf, X_gibberish_pattern])

# Get gibberish meta-features
nb_gib_proba = nb.predict_proba(X_gibberish)
lr_gib_proba = lr.predict_proba(X_gibberish)
svm_gib_proba = svm.predict_proba(X_gibberish)
rf_gib_proba = rf.predict_proba(X_gibberish)

X_gibberish_meta = np.hstack([nb_gib_proba, lr_gib_proba, svm_gib_proba, rf_gib_proba])

# Meta-learner predictions on gibberish
gib_meta_proba = meta_learner.predict_proba(X_gibberish_meta)
gib_confs = np.max(gib_meta_proba, axis=1)

print("  Gibberish avg confidence: %.1f%%" % (np.mean(gib_confs) * 100))
print("  Gibberish min confidence: %.1f%%" % (np.min(gib_confs) * 100))
print("  Gibberish max confidence: %.1f%%" % (np.max(gib_confs) * 100))

if np.mean(gib_confs) < 0.85:
    print("  Status: [OK] Appropriately uncertain")
else:
    print("  Status: [WARN] Still confident")

# =====================================================================
# PER-CLASS PERFORMANCE
# =====================================================================

print("\n" + "=" * 80)
print("PER-CLASS PERFORMANCE")
print("=" * 80)

meta_preds = meta_learner.predict(X_test_meta)
print("\n" + classification_report(y_test, meta_preds, 
                                   target_names=label_encoder.classes_))

# =====================================================================
# SAVE MODELS
# =====================================================================

print("\nSaving advanced stacking ensemble models...")

model_dir = os.path.join('..', 'backend', 'model')
os.makedirs(model_dir, exist_ok=True)

with open(os.path.join(model_dir, 'advanced_stack_nb.pkl'), 'wb') as f:
    pickle.dump(nb, f)
with open(os.path.join(model_dir, 'advanced_stack_lr.pkl'), 'wb') as f:
    pickle.dump(lr, f)
with open(os.path.join(model_dir, 'advanced_stack_svm.pkl'), 'wb') as f:
    pickle.dump(svm, f)
with open(os.path.join(model_dir, 'advanced_stack_rf.pkl'), 'wb') as f:
    pickle.dump(rf, f)
with open(os.path.join(model_dir, 'advanced_stack_meta.pkl'), 'wb') as f:
    pickle.dump(meta_learner, f)
with open(os.path.join(model_dir, 'label_encoder_advanced.pkl'), 'wb') as f:
    pickle.dump(label_encoder, f)
with open(os.path.join(model_dir, 'vectorizer_advanced.pkl'), 'wb') as f:
    pickle.dump(vectorizer, f)

print("[OK] Advanced stacking models saved")

# =====================================================================
# SUMMARY
# =====================================================================

print("\n" + "=" * 80)
print("SUMMARY: ADVANCED STACKING WITH GRADIENT BOOSTING META-LEARNER")
print("=" * 80)

print("\nArchitecture:")
print("  Level 0 (Base Learners):")
print("    - Naive Bayes (alpha=3.0)")
print("    - Logistic Regression (C=0.05, balanced)")
print("    - Calibrated SVM (C=0.05, balanced)")
print("    - Random Forest (100 trees, depth=15)")
print("\n  Level 1 (Meta-Learner):")
print("    - Gradient Boosting (50 estimators, depth=5)")
print("    - Input: 16-dim meta-features (4 learners x 4 classes)")

print("\nResults:")
print("  Test Accuracy: %.1f%%" % (meta_test_acc * 100))
print("  Gibberish Confidence: %.1f%%" % (np.mean(gib_confs) * 100))
print("  Overfitting Status: %s" % ("OK" if np.mean(gib_confs) < 0.85 else "WARN"))

print("\n" + "=" * 80)

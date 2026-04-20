"""
High-Accuracy Ensemble: Exploring Alternative Models
======================================================

Target: 94-95% accuracy while maintaining overfitting control

Strategies:
1. Add Random Forest as diverse base learner
2. Try Gradient Boosting
3. Voting classifier with weighted ensemble
4. Keep regularization & adversarial training
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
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
print("HIGH-ACCURACY ENSEMBLE: Exploring Alternative Base Learners")
print("=" * 80)

# =====================================================================
# 1. LOAD AND BALANCE DATA
# =====================================================================

print("\n[1/5] Loading and balancing data...")

df = pd.read_csv('dataset/dataset.csv')
df = df.drop_duplicates(subset=['text']).reset_index(drop=True)

# Balance to minimum class
min_class_size = df['label'].value_counts().min()
balanced_dfs = []
for label in df['label'].unique():
    class_df = df[df['label'] == label]
    balanced_dfs.append(class_df.sample(n=min_class_size, random_state=42))

df = pd.concat(balanced_dfs, ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

print("  Balanced dataset: %d samples (25%% each class)" % len(df))

# =====================================================================
# 2. FEATURES
# =====================================================================

print("\n[2/5] Extracting features...")

df['text_clean'] = df['text'].apply(preprocess)

# TF-IDF with balanced parameters (between 500 and 1000)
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

print("  Features: %d (TF-IDF: 750 + Pattern: 3)" % X.shape[1])

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# =====================================================================
# 3. TEST DIFFERENT ENSEMBLE STRATEGIES
# =====================================================================

print("\n[3/5] Training ensemble with diverse base learners...")

# Strategy 1: Voting Classifier with diverse learners
print("\n  Strategy 1: Weighted Voting Ensemble")
print("  Base learners: NB, LR, SVM, RF")

nb = MultinomialNB(alpha=3.0)
lr = LogisticRegression(C=0.05, max_iter=2000, random_state=42, 
                        class_weight='balanced', solver='lbfgs')
svm = CalibratedClassifierCV(
    LinearSVC(C=0.05, max_iter=2000, random_state=42, 
              class_weight='balanced'),
    method='sigmoid', cv=5
)

# Random Forest for diversity (but with regularization)
rf = RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42,
    class_weight='balanced',
    n_jobs=-1
)

# Train individual models
nb.fit(X_train, y_train)
lr.fit(X_train, y_train)
svm.fit(X_train, y_train)
rf.fit(X_train, y_train)

print("    NB:  %.1f%%" % (nb.score(X_test, y_test) * 100))
print("    LR:  %.1f%%" % (lr.score(X_test, y_test) * 100))
print("    SVM: %.1f%%" % (svm.score(X_test, y_test) * 100))
print("    RF:  %.1f%%" % (rf.score(X_test, y_test) * 100))

# Weighted voting (RF gets higher weight as it's more diverse)
voting_clf = VotingClassifier(
    estimators=[
        ('nb', nb),
        ('lr', lr),
        ('svm', svm),
        ('rf', rf)
    ],
    voting='soft',
    weights=[1, 1, 1, 2]  # RF weight 2x
)

voting_clf.fit(X_train, y_train)
voting_acc = voting_clf.score(X_test, y_test)
print("\n  Voting Classifier (weighted): %.1f%%" % (voting_acc * 100))

# =====================================================================
# 4. TEST ON GIBBERISH
# =====================================================================

print("\n[4/5] Gibberish robustness test...")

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

# Get voting predictions with probabilities
gib_proba = voting_clf.predict_proba(X_gibberish)
gib_confs = np.max(gib_proba, axis=1)

print("  Gibberish avg confidence: %.1f%%" % (np.mean(gib_confs) * 100))
print("  Gibberish min confidence: %.1f%%" % (np.min(gib_confs) * 100))

if np.mean(gib_confs) < 0.85:
    print("  Status: [OK] Appropriately uncertain")
else:
    print("  Status: [WARN] Still confident")

# =====================================================================
# 5. PER-CLASS PERFORMANCE
# =====================================================================

print("\n[5/5] Per-class performance (Voting Ensemble)...")

voting_preds = voting_clf.predict(X_test)
print("\n" + classification_report(y_test, voting_preds, 
                                   target_names=label_encoder.classes_))

# =====================================================================
# SAVE BEST MODELS
# =====================================================================

print("\nSaving voting ensemble models...")

model_dir = os.path.join('..', 'backend', 'model')
os.makedirs(model_dir, exist_ok=True)

with open(os.path.join(model_dir, 'voting_ensemble_nb.pkl'), 'wb') as f:
    pickle.dump(nb, f)
with open(os.path.join(model_dir, 'voting_ensemble_lr.pkl'), 'wb') as f:
    pickle.dump(lr, f)
with open(os.path.join(model_dir, 'voting_ensemble_svm.pkl'), 'wb') as f:
    pickle.dump(svm, f)
with open(os.path.join(model_dir, 'voting_ensemble_rf.pkl'), 'wb') as f:
    pickle.dump(rf, f)
with open(os.path.join(model_dir, 'voting_ensemble_final.pkl'), 'wb') as f:
    pickle.dump(voting_clf, f)
with open(os.path.join(model_dir, 'label_encoder_voting.pkl'), 'wb') as f:
    pickle.dump(label_encoder, f)
with open(os.path.join(model_dir, 'vectorizer_voting.pkl'), 'wb') as f:
    pickle.dump(vectorizer, f)

print("[OK] Voting ensemble models saved")

# =====================================================================
# SUMMARY
# =====================================================================

print("\n" + "=" * 80)
print("SUMMARY: VOTING ENSEMBLE WITH RANDOM FOREST")
print("=" * 80)

print("\nBase Learners:")
print("  - Naive Bayes (alpha=3.0)")
print("  - Logistic Regression (C=0.05, balanced weights)")
print("  - Calibrated SVM (C=0.05, balanced weights)")
print("  - Random Forest (100 trees, depth=15, regularized)")

print("\nEnsemble Method:")
print("  - Soft voting with weights: [1, 1, 1, 2]")
print("  - RF weight 2x due to diversity")

print("\nResults:")
print("  Test Accuracy: %.1f%%" % (voting_acc * 100))
print("  Gibberish Confidence: %.1f%%" % (np.mean(gib_confs) * 100))
print("  Gibberish Uncertainty: %s" % ("OK" if np.mean(gib_confs) < 0.85 else "WARN"))

print("\n" + "=" * 80)

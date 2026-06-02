"""
train.py — Train Logistic Regression and Random Forest models.
Saves all .pkl files to backend/models/

Usage:
    cd backend
    python train.py
    python train.py --data /path/to/custom_dataset.csv

Dataset required: UpdatedResumeDataSet.csv
Download: https://www.kaggle.com/datasets/gauravduttakiit/resume-dataset
"""

import os
import sys
import argparse
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

import nltk
for r in ["punkt", "stopwords", "punkt_tab"]:
    try:
        nltk.data.find(f"tokenizers/{r}" if "punkt" in r else f"corpora/{r}")
    except LookupError:
        nltk.download(r, quiet=True)

sys.path.insert(0, os.path.dirname(__file__))
from services.preprocess import clean_resume_text

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(MODEL_DIR, exist_ok=True)


def load_and_clean(file_path: str) -> pd.DataFrame:
    print(f"\n📂 Loading: {file_path}")
    df = pd.read_csv(file_path)

    if "Resume" not in df.columns or "Category" not in df.columns:
        raise ValueError("CSV must contain 'Resume' and 'Category' columns.")

    original_len = len(df)
    df = df.dropna(subset=["Resume", "Category"])
    df["Resume"] = df["Resume"].apply(clean_resume_text)
    df = df[df["Resume"].str.len() > 20]

    print(f"✅ {len(df)} usable samples (dropped {original_len - len(df)}) "
          f"across {df['Category'].nunique()} categories.")
    print(f"   Categories: {sorted(df['Category'].unique().tolist())}\n")
    return df


def train_logistic_regression(X, y, label_encoder):
    print("=" * 55)
    print("MODEL 1 — TF-IDF + Logistic Regression")
    print("=" * 55)

    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), sublinear_tf=True)
    X_vec = vectorizer.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_vec, y, test_size=0.2, random_state=42, stratify=y
    )

    model = LogisticRegression(solver="lbfgs", max_iter=1000, C=1.0)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy : {acc:.4f}  ({acc*100:.2f}%)\n")
    print(classification_report(y_test, y_pred, target_names=label_encoder.classes_, zero_division=0))

    joblib.dump(model,      os.path.join(MODEL_DIR, "model_lr.pkl"))
    joblib.dump(vectorizer, os.path.join(MODEL_DIR, "vectorizer_lr.pkl"))
    print("💾 Saved: model_lr.pkl, vectorizer_lr.pkl\n")
    return acc


def train_random_forest(X, y, label_encoder):
    print("=" * 55)
    print("MODEL 2 — TF-IDF + Random Forest")
    print("=" * 55)

    vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 1), sublinear_tf=True)
    X_vec = vectorizer.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_vec, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1, max_depth=None)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy : {acc:.4f}  ({acc*100:.2f}%)\n")
    print(classification_report(y_test, y_pred, target_names=label_encoder.classes_, zero_division=0))

    joblib.dump(model,      os.path.join(MODEL_DIR, "model_rf.pkl"))
    joblib.dump(vectorizer, os.path.join(MODEL_DIR, "vectorizer_rf.pkl"))
    print("💾 Saved: model_rf.pkl, vectorizer_rf.pkl\n")
    return acc


def main(data_path: str):
    df = load_and_clean(data_path)

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df["Category"])
    X = df["Resume"]

    # Save shared label encoder
    joblib.dump(label_encoder, os.path.join(MODEL_DIR, "label_encoder.pkl"))
    print("💾 Saved: label_encoder.pkl\n")

    lr_acc = train_logistic_regression(X, y, label_encoder)
    rf_acc = train_random_forest(X, y, label_encoder)

    print("=" * 55)
    print("✅ TRAINING COMPLETE")
    print(f"   Logistic Regression : {lr_acc*100:.2f}%")
    print(f"   Random Forest       : {rf_acc*100:.2f}%")
    best = "Logistic Regression" if lr_acc >= rf_acc else "Random Forest"
    print(f"   Best Model          : {best}")
    print("=" * 55)
    print("\nModels saved to backend/models/")
    print("Start the API with:  uvicorn main:app --reload --port 8000\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # Default: backend/UpdatedResumeDataSet.csv, then project root
    _default_csv = os.path.join(os.path.dirname(__file__), "UpdatedResumeDataSet.csv")
    if not os.path.exists(_default_csv):
        _root_csv = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "UpdatedResumeDataSet.csv"))
        if os.path.exists(_root_csv):
            _default_csv = _root_csv

    parser.add_argument(
        "--data", type=str, default=_default_csv,
        help="Path to resume CSV dataset"
    )
    args = parser.parse_args()

    if not os.path.exists(args.data):
        print(f"\n❌ Dataset not found: '{args.data}'")
        print("Download from: https://www.kaggle.com/datasets/gauravduttakiit/resume-dataset")
        print("Place UpdatedResumeDataSet.csv in the backend/ folder.\n")
        sys.exit(1)

    main(args.data)
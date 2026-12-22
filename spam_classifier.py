"""
Email Spam Classifier using the UCI Spambase dataset.
Spambase contains numeric features extracted from email messages and a target
label: 1 = spam, 0 = not spam.
"""
from pathlib import Path
import zipfile
import io
import requests
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
import joblib

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
DATA_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(exist_ok=True)

DATA_URL = "https://archive.ics.uci.edu/static/public/94/spambase.zip"

def main():
    print("1) Downloading UCI Spambase dataset...")
    response = requests.get(DATA_URL, timeout=60)
    response.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
        data_name = next(name for name in zf.namelist() if name.endswith("spambase.data"))
        with zf.open(data_name) as f:
            df = pd.read_csv(f, header=None)

    # The dataset has 57 numeric email features and the final spam label.
    feature_names = [f"feature_{i:02d}" for i in range(1, 58)]
    df.columns = feature_names + ["spam"]
    df.to_csv(DATA_DIR / "spambase.csv", index=False)

    print(f"Dataset shape: {df.shape}")
    print("\nFirst five rows:\n", df.head())
    print("\nClass counts (0 = not spam, 1 = spam):\n", df["spam"].value_counts())
    print("\nMissing values:", int(df.isna().sum().sum()))

    print("\n2) Exploratory Data Analysis")
    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x="spam")
    plt.title("Email Class Distribution (0 = Not Spam, 1 = Spam)")
    plt.xlabel("Class")
    plt.ylabel("Number of emails")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "class_distribution.png", dpi=150)
    plt.close()

    X = df[feature_names]
    y = df["spam"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("\n3) Training Gaussian Naive Bayes classifier")
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", GaussianNB())
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print("\n4) Model evaluation")
    print(f"Accuracy : {accuracy_score(y_test, predictions):.3f}")
    print(f"Precision: {precision_score(y_test, predictions):.3f}")
    print(f"Recall   : {recall_score(y_test, predictions):.3f}")
    print(f"F1-score : {f1_score(y_test, predictions):.3f}")
    print("\nClassification report:\n", classification_report(y_test, predictions))

    cm = confusion_matrix(y_test, predictions)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Not Spam", "Spam"],
                yticklabels=["Not Spam", "Spam"])
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    joblib.dump(model, ROOT / "spam_classifier.joblib")
    print("\nSaved model to spam_classifier.joblib")
    print("Done. This dataset uses engineered numeric email features, not raw email text.")

if __name__ == "__main__":
    main()

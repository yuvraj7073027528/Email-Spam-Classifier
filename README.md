# Email Spam Classifier

## Overview
A beginner-friendly binary classification project using the UCI Spambase dataset.

## Dataset
UCI Spambase contains 4,601 email examples represented by 57 numeric features extracted from message content, plus a label (1 = spam, 0 = not spam). The script downloads the official dataset automatically.

## Method
- Dataset download and inspection
- Class distribution visualization
- Stratified 80/20 train-test split
- StandardScaler + Gaussian Naive Bayes pipeline
- Evaluation using accuracy, precision, recall, F1-score, and a confusion matrix

## Run
```bash
pip install -r requirements.txt
python spam_classifier.py
```

Generated dataset and chart files are saved in `data/` and `outputs/`.

## Important limitation
This project predicts from the dataset's pre-extracted numeric email features. It does not accept arbitrary raw email text as input. This keeps the project focused on a transparent introductory classification workflow.

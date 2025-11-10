# src/evaluate.py
import joblib
import pandas as pd
from preprocess import load_data, prepare_df
from sklearn.metrics import classification_report, accuracy_score

model = joblib.load('../models/model.joblib')
df = load_data('../data/train.csv')
df = prepare_df(df)
X = df['text'].tolist()
y = df['label'].tolist()

preds = model.predict(X)
print("Accuracy on full dataset:", accuracy_score(y, preds))
print(classification_report(y, preds))

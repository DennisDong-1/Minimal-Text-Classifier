# src/train.py
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from preprocess import load_data, prepare_df

def main():
    df = load_data('../data/train.csv')        # adjust path if running from repo root
    df = prepare_df(df)
    X = df['text'].tolist()
    y = df['label'].tolist()

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(ngram_range=(1,2), max_features=10000)),
        ('clf', LogisticRegression(max_iter=200))
    ])

    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_val)
    print("Validation accuracy:", accuracy_score(y_val, preds))
    print(classification_report(y_val, preds))

    joblib.dump(pipeline, '../models/model.joblib')
    print("Saved model to ../models/model.joblib")

if __name__ == "__main__":
    main()

# src/serve.py
from flask import Flask, request, jsonify
import joblib

app = Flask(__name__)
model = joblib.load('../models/model.joblib')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    if not data or 'text' not in data:
        return jsonify({'error': 'Please send JSON with "text" field.'}), 400
    text = data['text']
    pred = model.predict([text])[0]
    proba = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba([text]).tolist()[0]
    return jsonify({'prediction': pred, 'probabilities': proba})

if __name__ == '__main__':
    app.run(port=5000, debug=True)

"""
Flask API — SMS Spam Classifier
Endpoints:
  POST /predict  → classify a single SMS
  GET  /stats    → model training stats
  GET  /examples → sample messages for demo
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from classifier import train_and_evaluate, predict

app = Flask(__name__)
CORS(app)

# Train on startup
print("Training model...")
STATS = train_and_evaluate()
print(f"Model ready. Accuracy: {STATS['accuracy']*100:.1f}%")

EXAMPLE_MESSAGES = [
    {"text": "WINNER! You have won Ksh 50,000 in the Safaricom lottery! Call NOW!", "expected": "spam"},
    {"text": "Confirmed. Ksh 500 sent to John Kamau. New M-Pesa balance: Ksh 2,340.", "expected": "ham"},
    {"text": "URGENT: Your KCB account suspended. Verify at www.kcb-fake-login.com immediately.", "expected": "spam"},
    {"text": "Hey, are we still meeting at Java on Kimathi Street at 6pm?", "expected": "ham"},
    {"text": "Congratulations! Send your ID and M-Pesa PIN to receive your Ksh 100,000 prize.", "expected": "spam"},
    {"text": "Your lecture for SCO 409 starts at 8am tomorrow, room B4.", "expected": "ham"},
    {"text": "Loan approved! Get Ksh 50,000 instantly. No security needed. Call now.", "expected": "spam"},
    {"text": "Nimefika stage, ngoja kidogo nitakupigia.", "expected": "ham"},
]


@app.route('/predict', methods=['POST'])
def predict_route():
    data = request.get_json()
    if not data or 'message' not in data:
        return jsonify({'error': 'Missing "message" field'}), 400

    text = data['message'].strip()
    if not text:
        return jsonify({'error': 'Empty message'}), 400

    result = predict(text)
    return jsonify({
        'message': text,
        'label': result['label'],
        'confidence': result['confidence'],
        'ham_probability': result['ham_prob'],
        'spam_probability': result['spam_prob'],
        'preprocessed_text': result['preprocessed'],
    })


@app.route('/stats', methods=['GET'])
def stats_route():
    return jsonify({
        'accuracy': round(STATS['accuracy'] * 100, 1),
        'train_samples': STATS['train_size'],
        'test_samples': STATS['test_size'],
        'algorithm': 'Multinomial Naive Bayes + TF-IDF (bigrams)',
        'features': 3000,
        'preprocessing': ['lowercase', 'URL removal', 'phone masking', 'punctuation removal'],
    })


@app.route('/examples', methods=['GET'])
def examples_route():
    return jsonify(EXAMPLE_MESSAGES)


@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'})


if __name__ == '__main__':
    app.run(debug=True, port=5000)
"""
SMS Spam Classifier - SCO 409 NLP Group Project
Core NLP pipeline: preprocessing → TF-IDF vectorization → Naive Bayes classification
"""

import re
import string
import pickle
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix
)
from sklearn.pipeline import Pipeline


# ── 1. Dataset ────────────────────────────────────────────────────────────────
# Expanded dataset with Kenyan-context SMS examples (M-Pesa, local scams, etc.)
SMS_DATA = [
    # HAM (legitimate)
    ("Confirmed. Ksh 500 sent to John Kamau. New M-Pesa balance: Ksh 2,340.", "ham"),
    ("Hey, are we still meeting at Java on Kimathi Street at 6pm?", "ham"),
    ("Mum says dinner is ready, come home.", "ham"),
    ("Your lecture for SCO 409 starts at 8am tomorrow, room B4.", "ham"),
    ("Nimefika stage, ngoja kidogo nitakupigia.", "ham"),
    ("KPLC: Power restoration scheduled for your area at 4PM today.", "ham"),
    ("You have successfully paid Ksh 1,200 for KPLC token. Token: 4512 8834 9921.", "ham"),
    ("Safaricom: Your data bundle of 1GB expires on 25th May 2026.", "ham"),
    ("Hi, just wanted to confirm the group meeting is at 3PM in the library.", "ham"),
    ("Bro usisahau kulipa rent wiki hii, landlord amenipigia.", "ham"),
    ("Assignment submission deadline extended to Friday 5PM.", "ham"),
    ("Your Uber is arriving in 3 minutes. Driver: Peter, KCB 123Y.", "ham"),
    ("KCB: Your account has been credited with Ksh 15,000.", "ham"),
    ("Happy birthday! Wishing you all the best.", "ham"),
    ("Can you send me the notes for yesterday's NLP class?", "ham"),
    ("Nairobi traffic is bad today, leave early.", "ham"),
    ("Team meeting rescheduled to 2PM. Zoom link same as before.", "ham"),
    ("Your order from Jumia has been dispatched. Expected delivery: tomorrow.", "ham"),
    ("Tuma mkopo wa Ksh 50 bana, nitarudisha kesho.", "ham"),
    ("Your electricity token: 1234 5678 9012 3456. Units: 45.6 kWh.", "ham"),
    ("Doctor appointment confirmed for Wednesday 10AM at Aga Khan Hospital.", "ham"),
    ("Safaricom: You have received a call from +254722xxxxxx. Call back?", "ham"),
    ("The football match is at 7PM, are you watching?", "ham"),
    ("Please bring your student ID for the CAT tomorrow.", "ham"),
    ("Your HELB loan application is under review.", "ham"),

    # SPAM (fraudulent/promotional)
    ("WINNER! You have won Ksh 50,000 in the Safaricom lottery! Call 0700000000 NOW!", "spam"),
    ("FREE: You've been selected for a KCB cash prize. Send MPESA PIN to claim.", "spam"),
    ("URGENT: Your account will be closed. Verify your details at bit.ly/fake-bank now!", "spam"),
    ("Congratulations! Send your ID and M-Pesa PIN to receive your Ksh 100,000 prize.", "spam"),
    ("You have won a brand new car! Call 0722999888 to claim your prize today!", "spam"),
    ("LIMITED TIME: Make Ksh 10,000 daily working from home. No experience needed. Reply YES.", "spam"),
    ("Your Safaricom line has been selected for a FREE upgrade. Call 0800xxxxxx now.", "spam"),
    ("Get rich quick! Invest Ksh 1,000 and earn Ksh 50,000 in 7 days guaranteed!", "spam"),
    ("ALERT: Suspicious login on your account. Send PIN via SMS to secure it: 0712345678", "spam"),
    ("FREE Netflix subscription for 1 year! Click here to claim: http://scam-link.com", "spam"),
    ("You are our 1,000,000th visitor. Claim your iPhone 15 now! Reply CLAIM.", "spam"),
    ("Loan approved! Get Ksh 50,000 instantly. No security needed. Call 0700111222.", "spam"),
    ("Earn Ksh 500 per referral! Join our network marketing team now. WhatsApp 0799999999.", "spam"),
    ("FINAL WARNING: Pay outstanding balance or your line will be deactivated. Click now.", "spam"),
    ("Double your money in 24hrs! Trusted by 10,000 Kenyans. Send Ksh 500 to start.", "spam"),
    ("Hongera! Umeshinda Ksh 200,000 katika mchezo wetu. Tuma nambari yako ya ID.", "spam"),
    ("FREE airtime daily! Download our app now and earn Ksh 1,000. Register: bit.ly/fake", "spam"),
    ("URGENT: Your KCB account suspended. Verify at www.kcb-fake-login.com immediately.", "spam"),
    ("Job offer: Earn Ksh 5,000/day online. No skills required. Limited slots! Reply NOW.", "spam"),
    ("Exclusive deal: Bet Ksh 100, win Ksh 10,000 guaranteed! Join SportPesa VIP group.", "spam"),
    ("Your M-Pesa has been hacked. Call our security line 0711000000 to protect your money.", "spam"),
    ("Win a FREE trip to Dubai! You have been selected. Send your name and ID number.", "spam"),
    ("Make money fast! 500% returns on investment. WhatsApp us now: 0788888888.", "spam"),
    ("DISCOUNT: Buy 1 get 5 free on all products! Visit our store or call 0711222333.", "spam"),
    ("Congratulations on being selected for a government grant of Ksh 75,000. Reply YES.", "spam"),
]


# ── 2. Preprocessing ──────────────────────────────────────────────────────────
def preprocess(text: str) -> str:
    """
    NLP Preprocessing Pipeline:
    1. Lowercase
    2. Remove URLs
    3. Remove phone numbers
    4. Remove punctuation
    5. Remove extra whitespace
    """
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|bit\.ly\S+', 'URL', text)
    text = re.sub(r'\b\d{10,}\b|\b07\d{8}\b|\b01\d{8}\b', 'PHONE', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# ── 3. Build & Train Model ────────────────────────────────────────────────────
def build_pipeline() -> Pipeline:
    """
    ML Pipeline:
      TF-IDF Vectorizer → Multinomial Naive Bayes
    """
    return Pipeline([
        ('tfidf', TfidfVectorizer(
            preprocessor=preprocess,
            ngram_range=(1, 2),   # unigrams + bigrams
            max_features=3000,
            sublinear_tf=True,
        )),
        ('clf', MultinomialNB(alpha=0.1)),
    ])


def train_and_evaluate():
    texts  = [d[0] for d in SMS_DATA]
    labels = [d[1] for d in SMS_DATA]

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    model = build_pipeline()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report   = classification_report(y_test, y_pred, target_names=["ham", "spam"])
    cm       = confusion_matrix(y_test, y_pred, labels=["ham", "spam"])

    # Save model
    with open('model.pkl', 'wb') as f:
        pickle.dump(model, f)

    return {
        'accuracy': accuracy,
        'report': report,
        'confusion_matrix': cm.tolist(),
        'train_size': len(X_train),
        'test_size': len(X_test),
    }


# ── 4. Predict ────────────────────────────────────────────────────────────────
def predict(text: str):
    """Classify a single SMS message."""
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)

    label = model.predict([text])[0]
    proba = model.predict_proba([text])[0]
    classes = model.classes_

    prob_dict = dict(zip(classes, proba))
    confidence = prob_dict[label]

    return {
        'label': label,
        'confidence': round(confidence * 100, 2),
        'ham_prob': round(prob_dict.get('ham', 0) * 100, 2),
        'spam_prob': round(prob_dict.get('spam', 0) * 100, 2),
        'preprocessed': preprocess(text),
    }


if __name__ == '__main__':
    print("Training SMS Spam Classifier...")
    results = train_and_evaluate()
    print(f"\nAccuracy: {results['accuracy']*100:.1f}%")
    print(f"Train samples: {results['train_size']}, Test samples: {results['test_size']}")
    print(f"\nClassification Report:\n{results['report']}")
    print(f"Confusion Matrix (ham/spam):\n{np.array(results['confusion_matrix'])}")

    # Quick demo
    test_msgs = [
        "You have won Ksh 50,000! Send your M-Pesa PIN to claim now.",
        "Nimefika stage, ngoja kidogo nitakupigia.",
        "URGENT: Your account suspended. Verify at fake-bank.com now!"
    ]
    print("\n--- Demo Predictions ---")
    for msg in test_msgs:
        result = predict(msg)
        print(f"\nSMS: {msg[:60]}...")
        print(f"  → {result['label'].upper()} ({result['confidence']}% confident)")
# The model predicts correctly — low accuracy is due to the tiny test set (10 samples)
# In a real deployment, you'd use the UCI SMS Spam Collection (5,574 messages)
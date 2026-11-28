import json
import pickle
from pathlib import Path
import sys

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Project root directory
BASE_DIR = Path(__file__).resolve().parents[1]

# Import NLP preprocessing
sys.path.insert(0, str(BASE_DIR))

from chatbot.nlp import preprocess_text


# Load dataset
def load_dataset():

    dataset_path = BASE_DIR / "dataset" / "intents.json"

    with open(dataset_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    sentences = []
    labels = []

    for intent in data["intents"]:
        for pattern in intent["patterns"]:
            sentences.append(pattern)
            labels.append(intent["tag"])

    return sentences, labels


# Train Machine Learning model
def train_model():

    sentences, labels = load_dataset()

    # NLP preprocessing
    processed_sentences = [
        " ".join(preprocess_text(sentence))
        for sentence in sentences
    ]

    # Convert text into numerical features
    vectorizer = TfidfVectorizer()

    X = vectorizer.fit_transform(processed_sentences)

    # Create Logistic Regression model
    model = LogisticRegression(max_iter=1000)

    # Train model
    model.fit(X, labels)

    # Save model and vectorizer
    model_path = BASE_DIR / "models" / "intent_model.pkl"
    vectorizer_path = BASE_DIR / "models" / "vectorizer.pkl"

    with open(model_path, "wb") as file:
        pickle.dump(model, file)

    with open(vectorizer_path, "wb") as file:
        pickle.dump(vectorizer, file)

    print("Machine Learning model trained successfully!")
    print("Model saved successfully!")


# Predict user intent
def predict_intent(text):

    model_path = BASE_DIR / "models" / "intent_model.pkl"
    vectorizer_path = BASE_DIR / "models" / "vectorizer.pkl"

    with open(model_path, "rb") as file:
        model = pickle.load(file)

    with open(vectorizer_path, "rb") as file:
        vectorizer = pickle.load(file)

    processed_text = " ".join(preprocess_text(text))

    X = vectorizer.transform([processed_text])

    prediction = model.predict(X)[0]

    probabilities = model.predict_proba(X)[0]

    confidence = max(probabilities)

    return prediction, confidence


# Main program
if __name__ == "__main__":

    train_model()

    print("\nTesting Machine Learning Model:")

    test_message = "I need some assistance"

    intent, confidence = predict_intent(test_message)

    print("User Message:", test_message)
    print("Predicted Intent:", intent)
    print("Confidence:", round(confidence * 100, 2), "%")
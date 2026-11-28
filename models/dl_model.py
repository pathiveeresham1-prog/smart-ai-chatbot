import json
import re
import sys
import torch
import torch.nn as nn

from pathlib import Path
from collections import Counter



BASE_DIR = Path(__file__).resolve().parents[1]
# Add project root to Python path
sys.path.insert(0,str(BASE_DIR))
# Import NLP preprocessing
from chatbot.nlp import preprocess_text
# Device configuration
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# Load dataset
def load_dataset():

    dataset_path = BASE_DIR / "dataset" / "intents.json"

    with open(dataset_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    sentences = []
    labels = []

    for intent in data["intents"]:
        for pattern in intent["patterns"]:
            sentences.append(preprocess_text(pattern))
            labels.append(intent["tag"])

    return sentences, labels


# Build vocabulary
sentences, labels = load_dataset()

word_counts = Counter(
    word for sentence in sentences for word in sentence
)

vocab = {
    word: index + 1
    for index, (word, _) in enumerate(word_counts.items())
}

label_names = sorted(set(labels))

label_to_index = {
    label: index
    for index, label in enumerate(label_names)
}

index_to_label = {
    index: label
    for label, index in label_to_index.items()
}

MAX_LENGTH = max(len(sentence) for sentence in sentences)


# Convert sentences into numerical sequences
def encode_sentence(sentence):

    words = preprocess_text(sentence)

    encoded = [
        vocab.get(word, 0)
        for word in words
    ]

    encoded = encoded[:MAX_LENGTH]

    encoded += [0] * (MAX_LENGTH - len(encoded))

    return encoded


# Neural Network
class ChatbotNN(nn.Module):

    def __init__(self, vocab_size, num_classes):

        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size + 1, 32, padding_idx=0
        )

        self.fc1 = nn.Linear(32, 64)
        self.relu = nn.ReLU()

        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, num_classes)

    def forward(self, x):

        embedded = self.embedding(x)

        # Average word embeddings
        x = embedded.mean(dim=1)

        x = self.fc1(x)
        x = self.relu(x)

        x = self.fc2(x)
        x = self.relu(x)

        x = self.fc3(x)

        return x


# Prepare training data
X = torch.tensor(
    [encode_sentence(" ".join(sentence)) for sentence in sentences],
    dtype=torch.long
).to(device)

y = torch.tensor(
    [label_to_index[label] for label in labels],
    dtype=torch.long
).to(device)


# Initialize model
model = ChatbotNN(
    len(vocab),
    len(label_names)
).to(device)
# Load previously trained model
checkpoint_path = BASE_DIR / "models" / "dl_model.pth"

if checkpoint_path.exists():

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state"])

    print("Deep Learning model loaded successfully!")

else:
    print("DL model not found. Please train the model first.")
criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01
)


# Train model
def train_model():

    model.train()

    epochs = 300

    for epoch in range(epochs):

        optimizer.zero_grad()

        outputs = model(X)

        loss = criterion(outputs, y)

        loss.backward()

        optimizer.step()

        if (epoch + 1) % 50 == 0:
            print(
                f"Epoch [{epoch + 1}/{epochs}], "
                f"Loss: {loss.item():.4f}"
            )

    torch.save(
        {
            "model_state": model.state_dict(),
            "vocab": vocab,
            "label_names": label_names,
            "max_length": MAX_LENGTH
        },
        BASE_DIR / "models" / "dl_model.pth"
    )

    print("\nDeep Learning model trained successfully!")


# Predict intent
def predict_intent(text):

    model.eval()

    encoded = encode_sentence(text)

    input_tensor = torch.tensor(
        [encoded],
        dtype=torch.long
    ).to(device)

    with torch.no_grad():

        outputs = model(input_tensor)

        probabilities = torch.softmax(outputs, dim=1)

        confidence, predicted = torch.max(
            probabilities, dim=1
        )

    intent = index_to_label[predicted.item()]

    return intent, confidence.item()


if __name__ == "__main__":

    train_model()

    test_message = "Hello how are you"

    intent, confidence = predict_intent(test_message)

    print("\nUser Message:", test_message)
    print("Predicted Intent:", intent)
    print("Confidence:", round(confidence * 100, 2), "%")

import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download required NLP datasets
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

# Initialize NLP tools
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()


def preprocess_text(text):

    # 1. Convert text to lowercase
    text = text.lower()

    # 2. Remove special characters and numbers
    text = re.sub(r'[^a-z\s]', '', text)

    # 3. Tokenization
    words = text.split()

    # 4. Remove stop words
    words = [
        word for word in words
        if word not in stop_words
    ]

    # 5. Lemmatization
    words = [
        lemmatizer.lemmatize(word)
        for word in words
    ]

    return words


# Test the function
if __name__ == "__main__":

    sentence = "HELLO!!! How ARE you doing today?"

    result = preprocess_text(sentence)

    print("Original Text:", sentence)
    print("Processed Text:", result)

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Model configuration
MODEL_NAME = "google/flan-t5-small"

print("Loading LLM model...")

# Select device
device = "cuda" if torch.cuda.is_available() else "cpu"

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Load pretrained model
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

model.to(device)
model.eval()

print("LLM loaded successfully!")


# Generate response
def generate_response(user_message, context=""):

    if context:

        prompt = f"""
        Answer the question using the provided context.

        If the answer is not available in the context,
        clearly say that the document does not contain
        the required information.

        Context:
        {context[:1800]}

        Question:
        {user_message}

        Answer:
        """

    else:

        prompt = (
            "You are a helpful AI chatbot. "
            "Answer clearly: " + user_message
        )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512
    ).to(device)

    with torch.no_grad():

        outputs = model.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=False
        )

    response = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    return response
# Test LLM
if __name__ == "__main__":

    message = "What is my name?"

    answer = generate_response(message)

    print("\nUser:", message)
    print("Bot:", answer)
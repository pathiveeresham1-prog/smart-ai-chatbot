const API_URL = "http://127.0.0.1:8000";

const chatBox = document.getElementById("chat-box");


// Display messages
function displayMessage(message, type) {

    const messageDiv = document.createElement("div");

    messageDiv.className =
        type === "user" ? "user-message" : "bot-message";

    messageDiv.textContent = message;

    chatBox.appendChild(messageDiv);

    chatBox.scrollTop = chatBox.scrollHeight;
}


// Send message to backend
async function sendMessage() {

    const input = document.getElementById("user-input");

    const message = input.value.trim();

    if (!message) return;

    displayMessage(message, "user");

    input.value = "";

    const loading = document.createElement("div");

    loading.className = "bot-message";

    loading.textContent = "AI is thinking...";

    chatBox.appendChild(loading);

    try {

        const response = await fetch(`${API_URL}/chat`, {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
                message: message
            })

        });

        if (!response.ok) {
            throw new Error(await response.text());
        }

        const data = await response.json();

        loading.remove();

        const botMessage = `
${data.bot_response}

----------------------------

ML Intent: ${data.ml_intent}
ML Confidence: ${(data.ml_confidence * 100).toFixed(2)}%

DL Intent: ${data.dl_intent}
DL Confidence: ${(data.dl_confidence * 100).toFixed(2)}%

RAG Context Used: ${data.rag_context_used ? "Yes" : "No"}
`;

        displayMessage(botMessage, "bot");

    }

    catch (error) {

        loading.remove();

        displayMessage(
            "Error connecting to backend: " + error.message,
            "bot"
        );

    }

}


// Upload PDF
async function uploadPDF() {

    const fileInput = document.getElementById("pdf-file");

    const status = document.getElementById("upload-status");

    const file = fileInput.files[0];

    if (!file) {

        status.textContent = "Please select a PDF first.";

        return;
    }

    if (!file.name.toLowerCase().endsWith(".pdf")) {

        status.textContent = "Only PDF files are supported.";

        return;
    }

    const formData = new FormData();

    formData.append("file", file);

    status.textContent = "Uploading PDF...";

    try {

        const response = await fetch(
            `${API_URL}/upload-pdf`,
            {
                method: "POST",
                body: formData
            }
        );

        if (!response.ok) {
            throw new Error(await response.text());
        }

        const data = await response.json();

        status.textContent =
            `PDF uploaded! ${data.total_chunks} chunks created.`;

    }

    catch (error) {

        status.textContent = "Upload failed: " + error.message;

    }

}


// Enter key support
function handleEnter(event) {

    if (event.key === "Enter") {
        sendMessage();
    }

}


// Clear chat
function clearChat() {

    chatBox.innerHTML = `
        <div class="bot-message">
            Hello! 👋 Welcome to Smart AI Chatbot.
            <br><br>
            How can I help you?
        </div>
    `;

}
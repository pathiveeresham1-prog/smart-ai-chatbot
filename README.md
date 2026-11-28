# 🤖 Smart AI Chatbot

An intelligent chatbot developed using Machine Learning, Deep Learning, Natural Language Processing (NLP), Large Language Models (LLMs), and Retrieval-Augmented Generation (RAG).

The chatbot understands user queries, predicts user intent, generates AI-powered responses, and answers questions based on uploaded PDF documents.

## 🚀 Features

- Machine Learning-based intent classification.
- Deep Learning-based intent prediction using PyTorch.
- NLP text preprocessing.
- LLM-powered response generation using FLAN-T5.
- Retrieval-Augmented Generation (RAG).
- PDF document upload and text extraction.
- Semantic search using Sentence Transformers and FAISS.
- FastAPI backend.
- Interactive web-based chat interface.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Machine Learning | Intent classification |
| Scikit-learn | ML model |
| PyTorch | Deep Learning |
| NLP | Text preprocessing |
| Hugging Face | LLM integration |
| FLAN-T5 | Response generation |
| Sentence Transformers | Text embeddings |
| FAISS | Vector similarity search |
| FastAPI | Backend development |
| HTML, CSS, JavaScript | Frontend development |

## 📁 Project Structure

```text
smart-ai-chatbot/
│
├── backend/
│   └── main.py
│
├── chatbot/
│   ├── chatbot.py
│   ├── llm.py
│   └── nlp.py
│
├── dataset/
│   └── intents.json
│
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
│
├── models/
│   ├── ml_model.py
│   └── dl_model.py
│
├── rag/
│   ├── document_loader.py
│   └── vector_store.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/pathiveeresham1-prog/smart-ai-chatbot.git
```

### 2. Navigate to the project

```bash
cd smart-ai-chatbot
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

## ▶️ Run the Application

### Start the FastAPI backend

```bash
uvicorn backend.main:app --reload
```

Backend:

```text
http://127.0.0.1:8000
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

### Start the frontend

Open `frontend/index.html` using the VS Code Live Server extension.

## 🔌 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Welcome message |
| GET | `/health` | Health check |
| POST | `/chat` | Send a message to chatbot |
| POST | `/upload-pdf` | Upload PDF documents |

## 🧠 AI Architecture

1. User enters a message.
2. NLP preprocessing cleans the input.
3. ML model predicts the intent.
4. DL model performs intent classification.
5. RAG retrieves relevant information from uploaded documents.
6. LLM generates the response.
7. FastAPI returns the response to the frontend.

## 🔮 Future Enhancements

- Conversation history and memory.
- Database integration.
- Improved LLM models.
- Persistent vector database.
- User authentication.
- Cloud deployment.
- Voice-based chatbot interaction.

## 👨‍💻 Developer

**Pathi Veeresham**

GitHub: https://github.com/pathiveeresham1-prog

## ⭐ Support

If you find this project interesting, consider giving it a star on GitHub!
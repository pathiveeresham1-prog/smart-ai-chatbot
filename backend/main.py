from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ML model
from models.ml_model import predict_intent as ml_predict

# DL model
from models.dl_model import predict_intent as dl_predict

# LLM
from chatbot.llm import generate_response

# RAG
from rag.document_loader import (
    extract_text_from_pdf,
    chunk_text
)

from rag.vector_store import VectorStore


app = FastAPI(
    title="Smart AI Chatbot",
    description="Chatbot using ML, DL, LLM and RAG",
    version="3.0.0"
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# Initialize vector store only when needed
rag_store = None


class ChatRequest(BaseModel):

    message: str


class ChatResponse(BaseModel):

    user_message: str

    ml_intent: str

    ml_confidence: float

    dl_intent: str

    dl_confidence: float

    bot_response: str

    rag_context_used: bool


@app.get("/")
def home():

    return {
        "status": "online",
        "message": "Smart AI Chatbot is running!"
    }


@app.get("/health")
def health():

    return {
        "status": "healthy"
    }


# PDF upload API
@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):

    global rag_store

    if not file.filename.lower().endswith(".pdf"):

        raise HTTPException(
            status_code=400,
            detail="Please upload a PDF file"
        )

    try:

        contents = await file.read()

        if not contents:
            raise HTTPException(
                status_code=400,
                detail="Uploaded PDF is empty"
            )

        text = extract_text_from_pdf(contents)

        if not text.strip():

            raise HTTPException(
                status_code=400,
                detail="No readable text found in PDF"
            )

        chunks = chunk_text(text)

        if not chunks:
            raise HTTPException(
                status_code=400,
                detail="Could not create document chunks"
            )

        if rag_store is None:
            rag_store = VectorStore()

        rag_store.add_documents(chunks)

        return {
            "message": "PDF uploaded successfully!",
            "filename": file.filename,
            "total_chunks": len(chunks)
        }

    except HTTPException:
        raise

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# Main Chat API
@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):

    user_message = request.message.strip()

    if not user_message:

        raise HTTPException(
            status_code=400,
            detail="Message cannot be empty"
        )

    try:

        # Machine Learning
        ml_intent, ml_confidence = ml_predict(
            user_message
        )

        # Deep Learning
        dl_intent, dl_confidence = dl_predict(
            user_message
        )

        # Retrieve document context
        context_chunks = []

        if rag_store is not None:

            context_chunks = rag_store.search(
                user_message,
                top_k=3
            )

        context = "\n\n".join(context_chunks)

        # Generate LLM response
        bot_response = generate_response(
            user_message,
            context=context
        )

        return {

            "user_message": user_message,

            "ml_intent": ml_intent,

            "ml_confidence": round(
                float(ml_confidence), 4
            ),

            "dl_intent": dl_intent,

            "dl_confidence": round(
                float(dl_confidence), 4
            ),

            "bot_response": bot_response,

            "rag_context_used": bool(context_chunks)

        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
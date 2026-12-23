from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.config import ALLOWED_ORIGINS
from app.rag import answer

app = FastAPI(title="GLAMIGO RAG API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    pertanyaan: str | None = None
    message: str | None = None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat")
def chat(req: ChatRequest):
    teks = req.pertanyaan or req.message
    if not teks:
        return {"jawaban": "Maaf, pertanyaan kosong."}
    return {"jawaban": answer(teks)}
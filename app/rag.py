import time
import random
import openai
import chromadb
from app.config import CHROMA_PATH, COLLECTION_NAME, CHAT_MODEL, EMBED_MODEL
from app.clients import llm, genai_client


def retrieve(question: str, top_k: int = 4):
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_collection(COLLECTION_NAME)

    q_emb = genai_client.models.embed_content(
        model=EMBED_MODEL,
        contents=question,
    ).embeddings[0].values

    result = collection.query(
        query_embeddings=[q_emb],
        n_results=top_k,
    )
    return result["documents"][0]


def answer(question: str) -> str:
    docs = retrieve(question)
    context = "\n\n---\n\n".join(docs)

    prompt = f"""Kamu adalah GLAMIGO, asisten informasi GLAMAPS.
Jawab HANYA berdasarkan konteks di bawah.
Jika informasi tidak ada dalam konteks, katakan: "Maaf, informasi tersebut belum tersedia di knowledge base GLAMAPS."
Gunakan bahasa Indonesia yang jelas dan ringkas.
Jangan gunakan simbol markdown seperti **, *, #, atau backtick. Gunakan teks biasa dan tanda strip (-) untuk daftar.

KONTEKS:
{context}

PERTANYAAN:
{question}
"""

    max_retries = 4
    for attempt in range(max_retries):
        try:
            response = llm.chat.completions.create(
                model=CHAT_MODEL,
                messages=[
                    {"role": "system", "content": "Kamu adalah asisten RAG yang patuh pada konteks."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
            )
            return response.choices[0].message.content

        except (
            openai.RateLimitError,
            openai.InternalServerError,
            openai.APITimeoutError,
            openai.APIConnectionError,
        ) as e:
            if attempt < max_retries - 1:
                wait_time = (2 ** attempt) + random.uniform(0, 1)
                print(f"[WARN] {type(e).__name__}, tunggu {wait_time:.2f} detik...")
                time.sleep(wait_time)
            else:
                print(f"[ERROR] Gagal setelah {max_retries} percobaan: {e}")
                return "Maaf, layanan AI sedang sibuk. Silakan coba lagi beberapa saat lagi."
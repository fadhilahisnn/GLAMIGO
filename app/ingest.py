import sys
from pathlib import Path
import chromadb

from app.config import CHROMA_PATH, COLLECTION_NAME, EMBED_MODEL
from app.clients import genai_client


def chunk_text(text: str, size: int = 800, overlap: int = 100):
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def embed_texts(texts: list[str]):
    result = genai_client.models.embed_content(
        model=EMBED_MODEL,
        contents=texts,
    )
    return [e.values for e in result.embeddings]


def ingest_file(path: str):
    text = Path(path).read_text(encoding="utf-8")
    chunks = chunk_text(text)
    embeddings = embed_texts(chunks)

    client = chromadb.PersistentClient(path=CHROMA_PATH)

    # Hapus collection lama kalau ada, supaya tidak dobel saat ingest ulang
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.get_or_create_collection(COLLECTION_NAME)

    ids = [f"doc-{i}" for i in range(len(chunks))]
    collection.add(ids=ids, documents=chunks, embeddings=embeddings)

    print(f"Berhasil masuk {len(chunks)} chunk ke collection '{COLLECTION_NAME}'")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Pakai: python -m app.ingest data/dokumen_glamaps.txt")
        sys.exit(1)
    ingest_file(sys.argv[1])
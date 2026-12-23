import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "glamaps")
CHAT_MODEL = os.getenv("CHAT_MODEL", "gemini-4-hydrogen")
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")
ALLOWED_ORIGINS = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",")]
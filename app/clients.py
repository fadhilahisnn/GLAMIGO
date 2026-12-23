import os
from openai import OpenAI
from google import genai
from app.config import GEMINI_API_KEY

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

llm = OpenAI(
    api_key=GROQ_API_KEY,
    base_url="https://api.groq.com/openai/v1"
)

genai_client = genai.Client(api_key=GEMINI_API_KEY)
from openai import OpenAI
from google import genai
from app.config import GEMINI_API_KEY

llm = OpenAI(
    api_key=GEMINI_API_KEY,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    timeout=30.0
)

genai_client = genai.Client(api_key=GEMINI_API_KEY)
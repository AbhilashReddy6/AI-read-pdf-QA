import os
import requests

BASE = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")

def chat(messages):
    response = requests.post(BASE + "/api/chat", json={"model": MODEL, "messages": messages, "stream": False, "options": {"temperature": 0}}, timeout=180)
    response.raise_for_status()
    return response.json()["message"]["content"]

def embed(texts):
    response = requests.post(BASE + "/api/embed", json={"model": os.getenv("EMBED_MODEL", "nomic-embed-text"), "input": texts}, timeout=180)
    response.raise_for_status()
    return response.json()["embeddings"]

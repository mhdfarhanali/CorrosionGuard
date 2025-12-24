import requests

OLLAMA_URL = "http://localhost:11434/api/chat"

def ollama_chat(messages, model="llama3"):
    """
    Chat with local Ollama model.

    messages = [
        {"role": "user" / "assistant", "content": "..."}
    ]
    """

    payload = {
        "model": model,
        "messages": messages,
        "stream": False
    }

    try:
        response = requests.post(OLLAMA_URL, json=payload)
        response.raise_for_status()
        data = response.json()
        return data["message"]["content"]
    except Exception as e:
        return f"Error contacting Ollama: {e}"
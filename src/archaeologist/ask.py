"""Ask the local model a question through the Ollama HTTP API."""

import httpx2

URL = "http://localhost:11434/api/chat"
MODEL = "qwen3:4b"


def ask(question: str) -> str:
    """Send one question and return the text of the answer."""
    body = {
        "model": MODEL,
        "stream": False,
        "messages": [{"role": "user", "content": question}],
    }
    # A local model can take minutes, the library gives up after 5 seconds by default.
    response = httpx2.post(URL, json=body, timeout=300)
    response.raise_for_status()
    data = response.json()
    return data["message"]["content"]


if __name__ == "__main__":
    print(ask("What is a git commit? Answer in one sentence."))

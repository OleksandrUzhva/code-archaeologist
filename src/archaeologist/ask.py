"""Ask the local model a question through the Ollama HTTP API."""

import httpx2

URL = "http://localhost:11434/api/chat"
MODEL = "qwen3:4b"

# The limit includes the hidden reasoning and has to fit into the 4096-token context window.
MAX_TOKENS = 3000

# The local model is free. Claude Haiku 5.5 prices in USD per million tokens show the scale.
INPUT_PRICE = 0.10
OUTPUT_PRICE = 0.50


def chat(system: str, user: str, schema: dict | None = None) -> dict:
    """Send a system rule and a user message, return the text with the number of tokens used.

    With a JSON schema the answer is limited to that format.
    """
    body = {
        "model": MODEL,
        "stream": False,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "options": {"temperature": 0, "num_predict": MAX_TOKENS},
    }
    if schema is not None:
        body["format"] = schema
        # Reasoning takes minutes and can use up the whole token limit.
        body["think"] = False
    # A local model can take minutes, the library gives up after 5 seconds by default.
    response = httpx2.post(URL, json=body, timeout=300)
    response.raise_for_status()
    data = response.json()
    # A cut-off answer comes with status 200, only this field tells it apart.
    if data["done_reason"] == "length":
        raise RuntimeError(f"The answer was cut off at {MAX_TOKENS} tokens")
    return {
        "text": data["message"]["content"],
        "input_tokens": data["prompt_eval_count"],
        "output_tokens": data["eval_count"],
    }


def ask(question: str) -> dict:
    """Send one question and return the answer text with the number of tokens used."""
    return chat("Always answer in Russian.", question)


def estimate_cost(input_tokens: int, output_tokens: int) -> float:
    """Return what this many tokens would cost in USD at the reference prices."""
    return (input_tokens * INPUT_PRICE + output_tokens * OUTPUT_PRICE) / 1_000_000


if __name__ == "__main__":
    answer = ask("What is a git commit? Answer in one sentence.")
    cost = estimate_cost(answer["input_tokens"], answer["output_tokens"])
    print(answer["text"])
    print(f"Tokens: {answer['input_tokens']} in, {answer['output_tokens']} out")
    print(f"Would cost about ${cost:.4f} with Claude Haiku 5.5")

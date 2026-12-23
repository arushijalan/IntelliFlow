"""Client for the locally running Ollama chat API."""
import requests
from settings import OLLAMA_CHAT_URL


def generate_answer_with_ollama(
    prompt: str,
    model_name: str,
    temperature: float = 0.1,
) -> str:
    """Send a non-streaming chat request to Ollama and return its answer."""
    payload = {
        "model": model_name,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a careful assistant. Ground every answer "
                    "in the supplied document context."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "options": {"temperature": temperature},
    }

    try:
        response = requests.post(OLLAMA_CHAT_URL, json=payload, timeout=180)
        response.raise_for_status()
        response_data = response.json()
        return response_data["message"]["content"].strip()
    except requests.exceptions.ConnectionError as exc:
        raise RuntimeError(
            "Could not connect to Ollama. Make sure Ollama is running "
            "and available at http://localhost:11434."
        ) from exc
    except requests.exceptions.Timeout as exc:
        raise RuntimeError(
            "The model took too long to respond. Try a smaller Ollama model "
            "or check your system resources."
        ) from exc
    except (requests.exceptions.RequestException, KeyError, ValueError) as exc:
        raise RuntimeError(f"Could not generate an answer with Ollama: {exc}") from exc

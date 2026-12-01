"""HTTP clients for Gemini generation and Ollama embeddings."""
import json
import os
import urllib.request

import numpy as np


class OllamaError(RuntimeError):
    pass


class GeminiError(RuntimeError):
    pass


def _post_json(url: str, payload: dict, timeout: int = 300, headers: dict | None = None) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **(headers or {})},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def gemini_generate(prompt: str) -> str:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise GeminiError("Chưa cấu hình GEMINI_API_KEY.")

    try:
        res = _post_json(
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent",
            {"contents": [{"parts": [{"text": prompt}]}]},
            timeout=60,
            headers={"x-goog-api-key": api_key},
        )
        parts = res["candidates"][0]["content"]["parts"]
        answer = "".join(part.get("text", "") for part in parts if not part.get("thought")).strip()
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        raise GeminiError("Gemini không trả về câu trả lời hợp lệ.") from exc
    if not answer:
        raise GeminiError("Gemini trả về câu trả lời rỗng.")
    return answer


def ollama_embed(texts: list[str], model: str = "bge-m3", host: str = "http://localhost:11434") -> np.ndarray:
    url = f"{host.rstrip('/')}/api/embed"
    try:
        res = _post_json(url, {"model": model, "input": texts})
    except OSError as exc:
        raise OllamaError(
            f"Không kết nối được Ollama tại {url}. Hãy chạy `ollama serve` và `ollama pull {model}`. Chi tiết: {exc}"
        ) from exc
    arr = np.asarray(res["embeddings"], dtype=float)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms

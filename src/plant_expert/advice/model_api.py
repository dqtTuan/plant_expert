"""Local Ollama clients for chat and embeddings."""
import json
import os
import urllib.request

import numpy as np

DEFAULT_CHAT_MODEL = "qwen3:4b-instruct-2507-q4_K_M"
DEFAULT_HOST = "http://127.0.0.1:11434"


class OllamaError(RuntimeError):
    pass


def ollama_chat_model() -> str:
    return os.getenv("OLLAMA_MODEL", "").strip() or DEFAULT_CHAT_MODEL


def _ollama_host(host: str | None = None) -> str:
    base = (host or os.getenv("OLLAMA_HOST", "")).strip() or DEFAULT_HOST
    if "://" not in base:
        base = f"http://{base}"
    return base.rstrip("/")


def _post_json(url: str, payload: dict, timeout: int = 300) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def ollama_chat(
    messages: list[dict[str, str]],
    *,
    model: str | None = None,
    host: str | None = None,
    temperature: float | None = None,
    format_json: bool = False,
    timeout: int = 180,
) -> str:
    model = model or ollama_chat_model()
    url = f"{_ollama_host(host)}/api/chat"
    payload: dict = {"model": model, "messages": messages, "stream": False}
    if temperature is not None:
        payload["options"] = {"temperature": temperature}
    if format_json:
        payload["format"] = "json"
    try:
        res = _post_json(url, payload, timeout=timeout)
        answer = res["message"]["content"].strip()
    except OSError as exc:
        raise OllamaError(
            f"Không gọi được Ollama tại {url}. Kiểm tra Ollama và chạy `ollama pull {model}`."
        ) from exc
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise OllamaError("Ollama không trả về câu trả lời hợp lệ.") from exc
    if not answer:
        raise OllamaError("Ollama trả về câu trả lời rỗng.")
    return answer


def ollama_generate(prompt: str, *, model: str | None = None, host: str | None = None) -> str:
    return ollama_chat([{"role": "user", "content": prompt}], model=model, host=host, timeout=120)


def ollama_embed(texts: list[str], model: str = "bge-m3", host: str | None = None) -> np.ndarray:
    url = f"{_ollama_host(host)}/api/embed"
    try:
        res = _post_json(url, {"model": model, "input": texts})
        arr = np.asarray(res["embeddings"], dtype=float)
        if arr.ndim != 2 or arr.shape[0] != len(texts) or arr.shape[1] == 0:
            raise ValueError("Phản hồi embedding không đúng kích thước.")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise OllamaError(
            f"Không kết nối được Ollama tại {url}. Hãy chạy `ollama serve` và `ollama pull {model}`. Chi tiết: {exc}"
        ) from exc
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms

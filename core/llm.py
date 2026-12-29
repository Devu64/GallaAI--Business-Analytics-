"""Small LLM client (standard library only). The provider is chosen by configuration."""
import json
import urllib.error
import urllib.request
from dataclasses import dataclass

# provider -> (default base URL, default model)
PROVIDERS = {
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "gemini-3.8-flash"),
    "anthropic": ("https://api.anthropic.com/v1", "claude-haiku-5-5"),
    "openai": ("https://api.openai.com/v1", ""),   # any OpenAI-compatible service: set the model
}


class LLMError(Exception):
    pass


@dataclass(frozen=True)
class Config:
    provider: str
    api_key: str
    model: str
    base_url: str


def load_config(secrets: dict, env: dict) -> tuple[Config | None, str]:
    """Secrets win over environment variables. Returns (config, reason it is missing)."""
    def get(name):
        return str(secrets.get(name) or env.get(name) or "").strip()
    key = get("GALLAAI_API_KEY")
    if not key:
        return None, "No API key is configured (GALLAAI_API_KEY)."
    provider = (get("GALLAAI_PROVIDER") or "gemini").lower()
    if provider not in PROVIDERS:
        return None, f"Unknown provider '{provider}'. Use one of: {', '.join(PROVIDERS)}."
    url, model = PROVIDERS[provider]
    url, model = get("GALLAAI_BASE_URL") or url, get("GALLAAI_MODEL") or model
    if not model:
        return None, "Set GALLAAI_MODEL for this provider."
    if not url.startswith("https://") and not url.startswith("http://localhost") \
            and not url.startswith("http://127.0.0.1"):
        return None, "GALLAAI_BASE_URL must use https."
    return Config(provider, key, model, url.rstrip("/")), ""


def complete(cfg: Config, system: str, messages: list[dict], timeout: int = 30) -> str:
    if cfg.provider == "anthropic":
        url = f"{cfg.base_url}/messages"
        headers = {"x-api-key": cfg.api_key, "anthropic-version": "2023-06-01"}
        body = {"model": cfg.model, "max_tokens": 2000, "system": system, "messages": messages}
    else:
        url = f"{cfg.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {cfg.api_key}"}
        body = {"model": cfg.model, "messages": [{"role": "system", "content": system}, *messages]}
    headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, json.dumps(body).encode(), headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.load(response)
        if cfg.provider == "anthropic":
            text = "".join(b.get("text", "") for b in data["content"] if b.get("type") == "text")
        else:
            text = data["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as e:
        hint = {401: "the API key was rejected", 403: "access was refused", 404: "model or URL not found",
                429: "rate limit reached"}.get(e.code, "the service returned an error")
        raise LLMError(f"HTTP {e.code}: {hint}") from None
    except (urllib.error.URLError, TimeoutError, OSError):
        raise LLMError("could not reach the AI service") from None
    except (KeyError, IndexError, TypeError, ValueError):
        raise LLMError("the AI service sent an unreadable reply") from None
    if not text or not text.strip():
        raise LLMError("the AI service sent an empty reply")
    return text.strip()

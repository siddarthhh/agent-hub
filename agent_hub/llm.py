"""The model-agnostic LLM layer.

Every tool in the stack asks for a model by a short profile name ("claude", "gemini", ...)
instead of importing a provider SDK. Swapping or adding a provider is a config change here,
not a code change in every tool.
"""

import os

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

from agent_hub.config import get_settings


def model_profiles() -> dict[str, str]:
    """Profile name -> "provider:model" string understood by init_chat_model."""
    s = get_settings()
    return {
        "claude": s.claude_model,
        "openai": s.openai_model,
        "gemini": s.gemini_model,
        "ollama": s.ollama_model,
    }


# CRM lookups don't need deep reasoning: keep "thinking" models fast and cheap.
# Remove an entry to use the provider's default reasoning depth.
LOW_LATENCY = {
    "google_genai": {"thinking_level": "low"},
    "openai": {"reasoning_effort": "low"},
}

# Environment variable each hosted provider needs. Ollama runs locally and needs none.
REQUIRED_KEYS = {
    "claude": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "gemini": "GOOGLE_API_KEY",
}


def has_api_key(profile: str) -> bool:
    key = REQUIRED_KEYS.get(profile)
    return key is None or bool(os.environ.get(key))


def enabled_profiles() -> list[str]:
    """Profiles the API offers: the ENABLED_MODELS subset (or all), and, when
    ONLY_CONFIGURED_MODELS is on, only those whose API key is set."""
    s = get_settings()
    wanted = [m.strip() for m in s.enabled_models.split(",") if m.strip()]
    profiles = [p for p in model_profiles() if not wanted or p in wanted]
    if s.only_configured_models:
        profiles = [p for p in profiles if has_api_key(p)]
    return profiles


def get_model(profile: str | None = None, temperature: float = 0.0) -> BaseChatModel:
    """Return a chat model for a profile name, or for a raw "provider:model" string."""
    profiles = model_profiles()
    name = profile or get_settings().default_model
    spec = profiles.get(name, name)
    if ":" not in spec:
        raise ValueError(f"Unknown model profile {name!r}. Known: {', '.join(profiles)}")
    provider = spec.split(":", 1)[0]
    return init_chat_model(
        spec, temperature=temperature, max_retries=2, **LOW_LATENCY.get(provider, {})
    )

"""The model-agnostic LLM layer.

Every tool in the stack asks for a model by a short profile name ("claude", "gemini", ...)
instead of importing a provider SDK. Swapping or adding a provider is a config change here,
not a code change in every tool.
"""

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


def enabled_profiles() -> list[str]:
    """Profiles the API offers: all of them, or the ENABLED_MODELS subset."""
    wanted = [m.strip() for m in get_settings().enabled_models.split(",") if m.strip()]
    return [p for p in model_profiles() if not wanted or p in wanted]


def get_model(profile: str | None = None, temperature: float = 0.0) -> BaseChatModel:
    """Return a chat model for a profile name, or for a raw "provider:model" string."""
    profiles = model_profiles()
    name = profile or get_settings().default_model
    spec = profiles.get(name, name)
    if ":" not in spec:
        raise ValueError(f"Unknown model profile {name!r}. Known: {', '.join(profiles)}")
    return init_chat_model(spec, temperature=temperature)

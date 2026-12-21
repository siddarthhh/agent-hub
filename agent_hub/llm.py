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


def get_model(profile: str | None = None, temperature: float = 0.0) -> BaseChatModel:
    """Return a chat model for a profile name, or for a raw "provider:model" string."""
    profiles = model_profiles()
    name = profile or get_settings().default_model
    spec = profiles.get(name, name)
    if ":" not in spec:
        raise ValueError(f"Unknown model profile {name!r}. Known: {', '.join(profiles)}")
    return init_chat_model(spec, temperature=temperature)

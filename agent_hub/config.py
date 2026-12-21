"""Settings, read from environment variables or a .env file."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    default_model: str = "claude"
    claude_model: str = "anthropic:claude-haiku-5-5"
    openai_model: str = "openai:gpt-5.4-mini"
    gemini_model: str = "google_genai:gemini-3.6-flash"
    ollama_model: str = "ollama:llama3.2"

    database_url: str = "sqlite:///./agent_hub.db"
    use_mcp: bool = False

    # Public demo settings. enabled_models limits which profiles the API offers
    # (comma-separated, empty = all). rate_limit_per_hour = 0 turns the limit off.
    enabled_models: str = ""
    only_configured_models: bool = False
    rate_limit_per_hour: int = 0
    max_question_chars: int = 500


@lru_cache
def get_settings() -> Settings:
    return Settings()

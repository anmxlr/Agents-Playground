import os
from pydantic import BaseModel

# =====================================================================
# CONFIGURATION MODULE FOR AGENT ACADEMY
# =====================================================================
# This file stores and retrieves settings for LLM providers, model names,
# API keys, and whether we should operate in local, API, or simulation modes.
# We use standard Pydantic models to easily serialize/deserialize settings from the UI.

class Settings(BaseModel):
    # The active provider for generating text:
    # "simulator" -> Mock agent behavior (offline, instant, no key or local server required)
    # "ollama"    -> Local Ollama runner (typically on http://localhost:11434)
    # "lmstudio"  -> Local LM Studio server (typically on http://localhost:1234)
    # "openai"    -> Standard OpenAI API
    # "gemini"    -> Google Gemini API (via OpenAI compatible endpoint or direct HTTP)
    provider: str = "simulator"

    # API endpoints for local LLM engines
    ollama_url: str = "http://localhost:11434/v1"
    lmstudio_url: str = "http://localhost:1234/v1"
    openai_url: str = "https://api.openai.com/v1"
    gemini_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"

    # Target model names
    # Note: local models must be pulled/downloaded first.
    ollama_model: str = "llama3"
    lmstudio_model: str = "meta-llama-3-8b-instruct"
    openai_model: str = "gpt-4o-mini"
    gemini_model: str = "gemini-1.5-flash"

    # API credentials for commercial cloud providers
    openai_api_key: str = ""
    gemini_api_key: str = ""

    # Shared model parameters
    temperature: float = 0.2
    max_tokens: int = 1000

# We keep a global, in-memory configurations state. In a real-world multi-user application,
# we might save this to a database, environment variables, or a config.json file.
current_settings = Settings()

def get_settings() -> Settings:
    """
    Returns the active settings singleton.
    In FastAPI, this function is used as a dependency injection point.
    """
    return current_settings

def update_settings(new_settings: Settings):
    """
    Overwrites the current settings configuration.
    Called when the user submits changes through the Settings panel in the frontend.
    """
    global current_settings
    current_settings = new_settings

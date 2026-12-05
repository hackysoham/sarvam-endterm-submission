"""
utils/config_loader.py
──────────────────────
Loads config.yaml and exposes a typed config dict throughout the pipeline.
"""
import os
import yaml
from pathlib import Path

ROOT = Path(__file__).parent.parent
CONFIG_PATH = ROOT / "config.yaml"

def load_config() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # Allow API key override from environment variable
    env_key = os.environ.get("TTS_API_KEY", "")
    if env_key:
        cfg["llm_api_key"] = env_key
    return cfg

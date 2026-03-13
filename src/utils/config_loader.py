import yaml
import os

def load_config(path="config/settings.yaml"):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Configuration file not found at: {path}")
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)
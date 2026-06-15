import yaml
import os
from pathlib import Path

# Resolve the project root directory so files can be found regardless of the working directory
BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = BASE_DIR / "config.yaml"

# Force HuggingFace / Transformers cache into the project directory to avoid polluting the system user folder
os.environ.setdefault("HF_HOME", str(BASE_DIR / ".cache" / "huggingface"))
os.environ.setdefault("TRANSFORMERS_CACHE", str(BASE_DIR / ".cache" / "transformers"))
os.environ.setdefault("HF_HUB_CACHE", str(BASE_DIR / ".cache" / "hub"))
os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", str(BASE_DIR / ".cache" / "sentence_transformers"))

def load_config():
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Config file not found: {CONFIG_PATH}")

    with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    # Security best practice: environment variables take precedence over config file values
    env_api_key = os.getenv("CLOUD_API_KEY")
    if env_api_key:
        cfg['cloud']['api_key'] = env_api_key

    # Convert relative paths to absolute paths (relative to the project root)
    cfg['models']['embedding_path'] = str(BASE_DIR / cfg['models']['embedding_path'])
    cfg['models']['distiller_path'] = str(BASE_DIR / cfg['models']['distiller_path'])
    cfg['storage']['db_path'] = str(BASE_DIR / cfg['storage']['db_path'])

    return cfg

# Instantiate a global config dict; other modules can simply import settings
settings = load_config()

import os
import yaml


_CONFIG_PATH = os.path.join(
    os.path.dirname(__file__), "..", "..", "config", "settings.yaml"
)
_config = None


def load_config(path: str = None) -> dict:
    """
    Carga la configuración desde settings.yaml.
    Cachea el resultado para no releer el fichero en cada llamada.
    """
    global _config
    if _config is not None:
        return _config

    config_path = path or _CONFIG_PATH
    with open(config_path, "r", encoding="utf-8") as f:
        _config = yaml.safe_load(f)
    return _config


def get(section: str, key: str = None):
    """
    Acceso rápido a valores de configuración.

    Ejemplos:
        get("data", "ticker")    -> "GOOGL"
        get("signals")           -> {"lstm_threshold": 1.5, ...}
    """
    cfg = load_config()
    section_data = cfg.get(section, {})
    if key is None:
        return section_data
    return section_data.get(key)

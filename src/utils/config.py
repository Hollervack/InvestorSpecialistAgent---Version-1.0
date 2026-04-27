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

    Comprueba primero los overrides per_ticker para el ticker activo
    (cfg["data"]["ticker"]) antes de caer al valor global. Así NVDA puede
    tener window=30 mientras el resto usa window=40 sin cambiar ningún
    otro módulo.

    Ejemplos:
        get("data", "ticker")    -> "GOOGL"
        get("signals")           -> {"lstm_threshold": 1.5, ...}
        get("model", "window")   -> 30  (si ticker activo es NVDA)
    """
    cfg = load_config()

    active_ticker = (cfg.get("data") or {}).get("ticker", "")
    if active_ticker:
        ticker_overrides = (cfg.get("per_ticker") or {}).get(active_ticker.upper(), {})
        if section in ticker_overrides:
            global_section = cfg.get(section, {}) or {}
            merged = {**global_section, **ticker_overrides[section]}
            if key is None:
                return merged
            val = merged.get(key)
            if val is not None:
                return val

    section_data = cfg.get(section, {})
    if key is None:
        return section_data
    return section_data.get(key)

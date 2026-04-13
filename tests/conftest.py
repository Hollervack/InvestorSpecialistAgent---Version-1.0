"""
conftest.py — configuración global de pytest.

Mockeamos yfinance y tensorflow antes de que pytest recoja los tests,
de modo que los módulos del proyecto se pueden importar sin necesidad
de tener esas librerías instaladas en el entorno de CI/test.
"""
import sys
from unittest.mock import MagicMock

# ── yfinance stub ──────────────────────────────────────────────────────────────
yfinance_mock = MagicMock()
sys.modules.setdefault("yfinance", yfinance_mock)

# ── tensorflow / keras stubs ───────────────────────────────────────────────────
for mod in [
    "tensorflow",
    "tensorflow.keras",
    "tensorflow.keras.models",
    "tensorflow.keras.layers",
    "tensorflow.keras.callbacks",
]:
    sys.modules.setdefault(mod, MagicMock())

"""
Tests para las funciones de versionado de modelos en src/models/lstm_model.py:
  - _model_filename
  - get_latest_model_path
  - list_model_versions
"""
import os
import pytest

from src.models.lstm_model import _model_filename, get_latest_model_path, list_model_versions


@pytest.fixture()
def fake_models_dir(tmp_path, monkeypatch):
    """
    Redirige MODELS_DIR al directorio temporal y devuelve su ruta
    para que los tests puedan crear ficheros ahí.
    """
    import src.models.lstm_model as m
    monkeypatch.setattr(m, "MODELS_DIR", str(tmp_path))
    return tmp_path


# ── _model_filename ────────────────────────────────────────────────────────────

class TestModelFilename:
    def test_contains_ticker_uppercase(self, fake_models_dir):
        path = _model_filename("aapl")
        assert "AAPL" in os.path.basename(path)

    def test_contains_lstm_and_keras_extension(self, fake_models_dir):
        path = _model_filename("GOOGL")
        assert "_lstm_" in path
        assert path.endswith(".keras")

    def test_timestamp_format(self, fake_models_dir):
        import re
        path = _model_filename("MSFT")
        # Esperamos YYYYMMDD_HHMM en el nombre
        assert re.search(r"\d{8}_\d{4}", os.path.basename(path))

    def test_path_inside_models_dir(self, fake_models_dir):
        path = _model_filename("GOOGL")
        assert path.startswith(str(fake_models_dir))


# ── get_latest_model_path ──────────────────────────────────────────────────────

class TestGetLatestModelPath:
    def test_raises_when_no_models(self, fake_models_dir):
        with pytest.raises(FileNotFoundError, match="AAPL"):
            get_latest_model_path("AAPL")

    def test_returns_only_model_when_one_exists(self, fake_models_dir):
        model_file = fake_models_dir / "GOOGL_lstm_20260101_0900.keras"
        model_file.touch()

        result = get_latest_model_path("GOOGL")
        assert result == str(model_file)

    def test_returns_most_recent_of_multiple(self, fake_models_dir):
        for ts in ("20260101_0900", "20260201_0900", "20260301_0900"):
            (fake_models_dir / f"GOOGL_lstm_{ts}.keras").touch()

        result = get_latest_model_path("GOOGL")
        assert "20260301_0900" in result

    def test_ticker_isolation(self, fake_models_dir):
        (fake_models_dir / "AAPL_lstm_20260101_0900.keras").touch()
        (fake_models_dir / "MSFT_lstm_20260301_0900.keras").touch()

        aapl = get_latest_model_path("AAPL")
        msft = get_latest_model_path("MSFT")
        assert "AAPL" in aapl
        assert "MSFT" in msft

    def test_case_insensitive_ticker(self, fake_models_dir):
        (fake_models_dir / "GOOGL_lstm_20260101_0900.keras").touch()

        result_lower = get_latest_model_path("googl")
        result_upper = get_latest_model_path("GOOGL")
        assert result_lower == result_upper


# ── list_model_versions ────────────────────────────────────────────────────────

class TestListModelVersions:
    def test_empty_when_no_models(self, fake_models_dir):
        assert list_model_versions("AAPL") == []

    def test_returns_sorted_list(self, fake_models_dir):
        timestamps = ["20260301_0900", "20260101_0900", "20260201_0900"]
        for ts in timestamps:
            (fake_models_dir / f"GOOGL_lstm_{ts}.keras").touch()

        versions = list_model_versions("GOOGL")
        basenames = [os.path.basename(v) for v in versions]
        assert basenames == sorted(basenames)

    def test_does_not_include_other_tickers(self, fake_models_dir):
        (fake_models_dir / "AAPL_lstm_20260101_0900.keras").touch()
        (fake_models_dir / "MSFT_lstm_20260101_0900.keras").touch()

        versions = list_model_versions("AAPL")
        assert all("AAPL" in v for v in versions)
        assert not any("MSFT" in v for v in versions)

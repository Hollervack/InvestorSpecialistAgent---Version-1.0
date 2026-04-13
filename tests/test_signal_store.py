"""
Tests unitarios para src/database/signal_store.py
Se usa una base de datos en memoria para no dejar ficheros en disco.
"""
import pytest
import os
import tempfile

from src.database import signal_store as store


@pytest.fixture(autouse=True)
def tmp_db(tmp_path, monkeypatch):
    """
    Redirige la base de datos a un fichero temporal para cada test
    y resetea la caché de config para que tome el nuevo path.
    """
    db_file = str(tmp_path / "test_signals.db")

    # Parchear el path que devuelve _db_path()
    monkeypatch.setattr(store, "_db_path", lambda: db_file)

    yield db_file


# ── init_db ────────────────────────────────────────────────────────────────────

class TestInitDb:
    def test_creates_db_file(self, tmp_db):
        store.init_db()
        assert os.path.exists(tmp_db)

    def test_idempotent(self, tmp_db):
        store.init_db()
        store.init_db()  # segunda llamada no debe lanzar error


# ── save_signal ────────────────────────────────────────────────────────────────

class TestSaveSignal:
    def test_returns_positive_id(self, tmp_db):
        row_id = store.save_signal(
            ticker="AAPL", current_price=150.0, signal="COMPRA", reason="test"
        )
        assert row_id > 0

    def test_saved_record_retrievable(self, tmp_db):
        store.save_signal(
            ticker="MSFT", current_price=300.0, signal="VENDE",
            reason="RSI alto", rsi=75.0, predicted_price=295.0,
            price_change_pct=-1.5,
        )
        signals = store.get_signals(ticker="MSFT")
        assert len(signals) == 1
        s = signals[0]
        assert s["ticker"] == "MSFT"
        assert s["signal"] == "VENDE"
        assert s["current_price"] == pytest.approx(300.0)
        assert s["rsi"] == pytest.approx(75.0)

    def test_multiple_tickers_isolated(self, tmp_db):
        store.save_signal("AAPL", 150.0, "COMPRA", "test")
        store.save_signal("GOOGL", 170.0, "ESPERA", "test")
        store.save_signal("AAPL", 152.0, "VENDE", "test")

        aapl = store.get_signals(ticker="AAPL")
        googl = store.get_signals(ticker="GOOGL")
        assert len(aapl) == 2
        assert len(googl) == 1

    def test_source_defaults_to_live(self, tmp_db):
        store.save_signal("AAPL", 150.0, "COMPRA", "test")
        s = store.get_signals(ticker="AAPL")[0]
        assert s["source"] == "live"

    def test_backtest_source_stored(self, tmp_db):
        store.save_signal("AAPL", 150.0, "COMPRA", "test", source="backtest")
        s = store.get_signals(ticker="AAPL", source="backtest")[0]
        assert s["source"] == "backtest"


# ── get_signals ────────────────────────────────────────────────────────────────

class TestGetSignals:
    def test_returns_empty_list_when_no_data(self, tmp_db):
        assert store.get_signals() == []

    def test_limit_respected(self, tmp_db):
        for i in range(10):
            store.save_signal("AAPL", 100.0 + i, "ESPERA", "test")
        result = store.get_signals(limit=3)
        assert len(result) == 3

    def test_ordered_by_most_recent(self, tmp_db):
        store.save_signal("AAPL", 100.0, "COMPRA", "primero")
        store.save_signal("AAPL", 101.0, "VENDE",  "segundo")
        signals = store.get_signals(ticker="AAPL")
        # El más reciente debe ser el primero
        assert signals[0]["current_price"] == pytest.approx(101.0)

    def test_filter_by_source(self, tmp_db):
        store.save_signal("AAPL", 100.0, "COMPRA", "live",     source="live")
        store.save_signal("AAPL", 101.0, "VENDE",  "backtest", source="backtest")
        live      = store.get_signals(ticker="AAPL", source="live")
        backtest  = store.get_signals(ticker="AAPL", source="backtest")
        assert len(live)     == 1
        assert len(backtest) == 1


# ── get_summary ────────────────────────────────────────────────────────────────

class TestGetSummary:
    def test_empty_summary(self, tmp_db):
        result = store.get_summary("AAPL")
        assert result == {}

    def test_counts_by_signal(self, tmp_db):
        store.save_signal("AAPL", 100.0, "COMPRA", "t", price_change_pct=2.0)
        store.save_signal("AAPL", 101.0, "COMPRA", "t", price_change_pct=1.0)
        store.save_signal("AAPL", 102.0, "VENDE",  "t", price_change_pct=-1.0)

        summary = store.get_summary("AAPL")
        assert summary["COMPRA"]["total"] == 2
        assert summary["VENDE"]["total"]  == 1
        assert summary["COMPRA"]["avg_change_pct"] == pytest.approx(1.5)

    def test_ticker_isolation(self, tmp_db):
        store.save_signal("AAPL",  100.0, "COMPRA", "t")
        store.save_signal("GOOGL", 170.0, "VENDE",  "t")

        assert "COMPRA" in store.get_summary("AAPL")
        assert "VENDE"  in store.get_summary("GOOGL")
        assert "VENDE"  not in store.get_summary("AAPL")

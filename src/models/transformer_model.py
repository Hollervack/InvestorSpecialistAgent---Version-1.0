"""
Transformer para series temporales financieras (PyTorch + MPS/CUDA/CPU).

Arquitectura:
  Input (batch, seq_len, n_features)
  → Linear projection: n_features → d_model
  → Learnable positional embedding: (seq_len, d_model)
  → TransformerEncoderLayer × n_layers  (Pre-norm, batch_first=True)
  → Mean pooling → (batch, d_model)
  → Linear(d_model, 1) → Sigmoid
  → Probabilidad de subida [0, 1]

Device priority: MPS (Apple Silicon M3 Pro) > CUDA > CPU.
"""
from __future__ import annotations

import glob
import json
import os
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.utils.config import get
from src.utils.logger import get_logger

logger = get_logger(__name__)

MODELS_DIR = "src/models"


def _get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ── Arquitectura ───────────────────────────────────────────────────────────────

class StockTransformer(nn.Module):
    """Transformer encoder pequeño para clasificación binaria de series temporales."""

    def __init__(self, n_features: int, d_model: int, n_heads: int,
                 n_layers: int, d_ff: int, dropout: float, seq_len: int):
        super().__init__()
        self.input_proj    = nn.Linear(n_features, d_model)
        self.pos_embedding = nn.Embedding(seq_len, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,
            norm_first=True,   # Pre-LN: más estable que Post-LN para datasets pequeños
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=n_layers, enable_nested_tensor=False
        )
        self.head = nn.Linear(d_model, 1)  # devuelve logits; sigmoid en inferencia

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, n_features)
        positions = torch.arange(x.size(1), device=x.device)
        x = self.input_proj(x) + self.pos_embedding(positions)  # (batch, seq, d_model)
        x = self.encoder(x)                                      # (batch, seq, d_model)
        x = x.mean(dim=1)                                        # mean pool → (batch, d_model)
        return self.head(x).squeeze(-1)                          # (batch,)


# ── Wrapper con interfaz Keras ─────────────────────────────────────────────────

class TransformerWrapper:
    """
    Expone la misma interfaz que un modelo Keras:
      .predict(X, verbose=0) → np.ndarray shape (n, 1)
      .input_shape            → (None, seq_len, n_features)

    Esto permite usar el Transformer en ensemble.py sin ningún cambio.
    """

    def __init__(self, model: StockTransformer, device: torch.device, config: dict):
        self.model       = model
        self.device      = device
        self._config     = config
        self.input_shape = (None, config["seq_len"], config["n_features"])

    def predict(self, X: np.ndarray, verbose: int = 0) -> np.ndarray:
        self.model.eval()
        tensor = torch.from_numpy(X.astype(np.float32)).to(self.device)
        with torch.no_grad():
            logits = self.model(tensor)
            probs  = torch.sigmoid(logits).cpu().numpy()
        return probs.reshape(-1, 1)   # (n, 1) — igual que Keras model.predict()

    def save(self, path: str) -> None:
        """Guarda state_dict en .pt y la configuración del modelo en .json junto al fichero."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(self.model.state_dict(), path)
        cfg_path = path.replace(".pt", "_config.json")
        with open(cfg_path, "w") as f:
            json.dump(self._config, f)
        logger.info("Transformer guardado en %s", path)

    @property
    def val_loss(self) -> float:
        """Mejor val_loss registrado durante el entrenamiento (menor = mejor)."""
        return self._config.get("val_loss", float("inf"))

    @property
    def val_acc(self) -> float:
        """Accuracy direccional en validación en el mejor epoch (0-1)."""
        return self._config.get("val_acc", 0.5)

    @classmethod
    def load(cls, path: str) -> TransformerWrapper:
        """Reconstruye un TransformerWrapper desde el .pt y el _config.json asociado."""
        cfg_path = path.replace(".pt", "_config.json")
        with open(cfg_path) as f:
            config = json.load(f)
        device = _get_device()
        model  = StockTransformer(
            n_features=config["n_features"],
            d_model=config["d_model"],
            n_heads=config["n_heads"],
            n_layers=config["n_layers"],
            d_ff=config["d_ff"],
            dropout=config["dropout"],
            seq_len=config["seq_len"],
        )
        model.load_state_dict(
            torch.load(path, map_location=device, weights_only=True)
        )
        model.to(device)
        model.eval()
        return cls(model, device, config)


# ── Versionado ─────────────────────────────────────────────────────────────────

def _transformer_filename(ticker: str, variant: str = "long") -> str:
    """Genera la ruta de destino para un nuevo Transformer con timestamp."""
    ts = datetime.now().strftime("%Y%m%d_%H%M")
    return os.path.join(MODELS_DIR, f"{ticker.upper()}_transformer_{variant}_{ts}.pt")


def get_latest_transformer_path(ticker: str, variant: str = "long") -> str:
    """Devuelve la ruta del Transformer más reciente para el ticker y variante."""
    t          = ticker.upper()
    candidates = sorted(glob.glob(
        os.path.join(MODELS_DIR, f"{t}_transformer_{variant}_*.pt")
    ))
    if not candidates:
        raise FileNotFoundError(
            f"No se encontró Transformer '{variant}' para '{ticker}' en {MODELS_DIR}. "
            "Ejecuta: python -m src.main train"
        )
    latest = candidates[-1]
    logger.debug("Transformer %s más reciente para %s: %s", variant, ticker, latest)
    return latest


def get_latest_short_transformer_path(ticker: str) -> str | None:
    """Devuelve la ruta del Transformer corto más reciente, o None si no existe."""
    candidates = sorted(glob.glob(
        os.path.join(MODELS_DIR, f"{ticker.upper()}_transformer_short_*.pt")
    ))
    return candidates[-1] if candidates else None


# ── Construcción ───────────────────────────────────────────────────────────────

def build_transformer(
    seq_len: int,
    n_features: int,
) -> tuple[StockTransformer, dict, torch.device]:
    """
    Construye un StockTransformer con los hiperparámetros del config.

    Returns:
        (model, config_dict, device)
    """
    cfg = {
        "n_features": n_features,
        "seq_len":    seq_len,
        "d_model":    get("transformer", "d_model"),
        "n_heads":    get("transformer", "n_heads"),
        "n_layers":   get("transformer", "n_layers"),
        "d_ff":       get("transformer", "d_ff"),
        "dropout":    get("transformer", "dropout"),
    }
    device = _get_device()
    model  = StockTransformer(**cfg)
    model.to(device)

    n_params = sum(p.numel() for p in model.parameters())
    logger.info(
        "Transformer construido | seq_len=%d | n_features=%d | d_model=%d | "
        "n_heads=%d | n_layers=%d | params=%s | device=%s",
        seq_len, n_features, cfg["d_model"], cfg["n_heads"], cfg["n_layers"],
        f"{n_params:,}", device,
    )
    return model, cfg, device


# ── Entrenamiento ──────────────────────────────────────────────────────────────

def train_transformer(
    model: StockTransformer,
    cfg: dict,
    device: torch.device,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    ticker: str = None,
    variant: str = "long",
    epochs: int = None,
    patience: int = None,
    save: bool = True,
) -> tuple[TransformerWrapper, str | None]:
    """
    Entrena el Transformer con early stopping.

    Args:
        save:    Si False, entrena sin guardar en disco (útil para walk-forward).
        epochs:  Sobreescribe model.epochs del config (para walk-forward rápido).
        patience: Sobreescribe model.early_stopping_patience del config.

    Returns:
        (TransformerWrapper, ruta_guardada_o_None)
    """
    ticker     = (ticker or get("data", "ticker")).upper()
    epochs     = epochs   or get("model", "epochs")
    patience   = patience or get("model", "early_stopping_patience")
    batch_size = get("model", "batch_size")
    lr           = get("transformer", "learning_rate")
    weight_decay = get("transformer", "weight_decay") or 1e-5

    X_tr = torch.from_numpy(X_train.astype(np.float32))
    y_tr = torch.from_numpy(y_train.astype(np.float32))
    X_te = torch.from_numpy(X_test.astype(np.float32))
    y_te = torch.from_numpy(y_test.astype(np.float32))

    train_loader = DataLoader(
        TensorDataset(X_tr, y_tr),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )

    # pos_weight corrige el sesgo hacia la clase mayoritaria ("baja").
    # Ejemplo: 41% up → pos_weight ≈ 1.44 → el modelo penaliza más los FN de subida.
    pct_up    = float(y_train.mean())
    pos_w     = torch.tensor([(1.0 - pct_up) / max(pct_up, 1e-6)], dtype=torch.float32).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    # CosineAnnealingWarmRestarts: LR oscila entre lr y ~0, con reinicios cada T_0 epochs.
    # Ayuda a escapar mínimos locales mejor que ReduceLROnPlateau en datasets pequeños.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=50, T_mult=2, eta_min=lr * 0.01,
    )

    best_val_loss = float("inf")
    best_val_acc  = 0.0
    best_state    = None
    no_improve    = 0

    logger.info(
        "Entrenando Transformer | ticker=%s | variant=%s | epochs=%d | "
        "batch=%d | lr=%.0e | device=%s",
        ticker, variant, epochs, batch_size, lr, device,
    )

    for epoch in range(1, epochs + 1):
        # ── Train ─────────────────────────────────────────────────────────────
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X_batch), y_batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item() * len(X_batch)
        train_loss /= len(X_train)

        # ── Validation ────────────────────────────────────────────────────────
        model.eval()
        with torch.no_grad():
            val_logits = model(X_te.to(device))
            val_loss   = criterion(val_logits, y_te.to(device)).item()
            val_probs  = torch.sigmoid(val_logits).cpu()
            val_acc    = ((val_probs >= 0.5).float() == y_te).float().mean().item()

        scheduler.step(epoch - 1)  # CosineAnnealingWarmRestarts usa el epoch como paso

        # ── Early stopping ────────────────────────────────────────────────────
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc  = val_acc
            best_state    = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve    = 0
        else:
            no_improve += 1

        if epoch % 50 == 0 or epoch == 1:
            logger.info(
                "Epoch %4d/%d | train=%.4f | val=%.4f | val_acc=%.1f%%",
                epoch, epochs, train_loss, val_loss, val_acc * 100,
            )

        if no_improve >= patience:
            logger.info(
                "Early stopping en epoch %d | best val_loss=%.4f | best val_acc=%.1f%%",
            epoch, best_val_loss, best_val_acc * 100,
            )
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    cfg["val_loss"] = best_val_loss
    cfg["val_acc"]  = best_val_acc
    wrapper   = TransformerWrapper(model, device, cfg)
    save_path = None
    if save:
        save_path = _transformer_filename(ticker, variant)
        wrapper.save(save_path)

    return wrapper, save_path


# ── Deep Ensemble ──────────────────────────────────────────────────────────────

class TransformerEnsembleWrapper:
    """
    Envuelve N TransformerWrapper entrenados con distintas semillas.

    Interfaz idéntica a TransformerWrapper:
      .predict(X, verbose=0)          → np.ndarray (n, 1)  — media de las N semillas
      .predict_with_uncertainty(X)    → (means, stds)  ambos (n,)
      .input_shape                    → igual que el primer wrapper

    Cuando sólo hay 1 modelo (fallback), std=0 para todos los samples.
    """

    def __init__(self, wrappers: list):
        if not wrappers:
            raise ValueError("TransformerEnsembleWrapper requiere al menos 1 wrapper.")
        self.wrappers    = wrappers
        self.input_shape = wrappers[0].input_shape

    def predict(self, X: np.ndarray, verbose: int = 0) -> np.ndarray:
        preds = np.stack([w.predict(X, verbose=verbose) for w in self.wrappers])
        return preds.mean(axis=0)  # (n, 1)

    def predict_with_uncertainty(self, X: np.ndarray):
        """Devuelve (medias, desv. estándar) shape (n,) cada una."""
        preds = np.stack([w.predict(X, verbose=0).flatten() for w in self.wrappers])
        return preds.mean(axis=0), preds.std(axis=0)


def _ensemble_ts(ticker: str, variant: str, seed: int, ts: str) -> str:
    return os.path.join(MODELS_DIR, f"{ticker.upper()}_transformer_{variant}_s{seed}_{ts}.pt")


def get_latest_transformer_ensemble(ticker: str, variant: str = "long") -> TransformerEnsembleWrapper:
    """
    Carga el ensemble de Transformers más reciente (todos los seeds del mismo timestamp).
    Si no existen modelos con seed, cae en un único modelo (retrocompatibilidad).
    """
    t = ticker.upper()
    seed_candidates = sorted(glob.glob(
        os.path.join(MODELS_DIR, f"{t}_transformer_{variant}_s[0-9]_*.pt")
    ))

    if not seed_candidates:
        # Retrocompatibilidad: modelo individual sin seeds
        single = get_latest_transformer_path(ticker, variant)
        logger.debug("Ensemble fallback a modelo individual: %s", single)
        return TransformerEnsembleWrapper([TransformerWrapper.load(single)])

    # Agrupar por timestamp (últimas 2 partes: YYYYMMDD_HHMM)
    from collections import defaultdict
    by_ts: dict[str, list] = defaultdict(list)
    for path in seed_candidates:
        base  = os.path.splitext(os.path.basename(path))[0]
        parts = base.split("_")
        ts    = f"{parts[-2]}_{parts[-1]}"
        by_ts[ts].append(path)

    latest_ts  = sorted(by_ts.keys())[-1]
    seed_paths = sorted(by_ts[latest_ts])
    all_wrappers = [TransformerWrapper.load(p) for p in seed_paths]

    # Filtrar semillas con val_loss excesivamente alto (modelo divergente)
    # Threshold: media + 1 desv. estándar de los val_loss
    losses = [w.val_loss for w in all_wrappers]
    if len(losses) > 1:
        mean_l = float(np.mean(losses))
        std_l  = float(np.std(losses))
        threshold = mean_l + std_l
        wrappers = [w for w in all_wrappers if w.val_loss <= threshold]
        if not wrappers:
            wrappers = all_wrappers  # fallback: usar todos si todos son malos
        n_filtered = len(all_wrappers) - len(wrappers)
        if n_filtered:
            logger.info(
                "Ensemble Transformer: %d seed(s) descartadas por val_loss alto (umbral=%.4f)",
                n_filtered, threshold,
            )
    else:
        wrappers = all_wrappers

    logger.info(
        "Ensemble Transformer cargado | variant=%s | seeds=%d/%d | ts=%s",
        variant, len(wrappers), len(all_wrappers), latest_ts,
    )
    return TransformerEnsembleWrapper(wrappers)


def get_latest_short_transformer_ensemble(ticker: str):
    """
    Devuelve el ensemble corto más reciente, o None si no existe ninguno.
    """
    t = ticker.upper()
    seed_candidates = sorted(glob.glob(
        os.path.join(MODELS_DIR, f"{t}_transformer_short_s[0-9]_*.pt")
    ))

    if not seed_candidates:
        # Retrocompatibilidad
        candidates = sorted(glob.glob(
            os.path.join(MODELS_DIR, f"{t}_transformer_short_*.pt")
        ))
        if not candidates:
            return None
        try:
            return TransformerEnsembleWrapper([TransformerWrapper.load(candidates[-1])])
        except Exception as e:
            logger.warning("No se pudo cargar Transformer corto: %s", e)
            return None

    from collections import defaultdict
    by_ts: dict[str, list] = defaultdict(list)
    for path in seed_candidates:
        base  = os.path.splitext(os.path.basename(path))[0]
        parts = base.split("_")
        ts    = f"{parts[-2]}_{parts[-1]}"
        by_ts[ts].append(path)

    latest_ts  = sorted(by_ts.keys())[-1]
    wrappers   = [TransformerWrapper.load(p) for p in sorted(by_ts[latest_ts])]
    return TransformerEnsembleWrapper(wrappers)


def train_transformer_ensemble(
    seq_len: int,
    n_features: int,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    ticker: str = None,
    variant: str = "long",
    n_seeds: int = None,
    epochs: int = None,
    patience: int = None,
    save: bool = True,
) -> tuple[TransformerEnsembleWrapper, list]:
    """
    Entrena N Transformers con diferentes semillas aleatorias y los devuelve como ensemble.

    Cada semilla usa el mismo hiperparámetro pero inicialización diferente,
    lo que reduce la varianza del ensemble y permite medir incertidumbre epistémica:
    si los N modelos discrepan (std alta), la señal se suprime (ESPERA).

    Args:
        n_seeds:  Número de semillas (por defecto lee transformer.n_ensemble_seeds del config).
        save:     Si False, no guarda en disco (útil para walk-forward).

    Returns:
        (TransformerEnsembleWrapper, lista_de_rutas_guardadas_o_None)
    """
    ticker  = (ticker or get("data", "ticker")).upper()
    n_seeds = n_seeds or get("transformer", "n_ensemble_seeds") or 3

    ts       = datetime.now().strftime("%Y%m%d_%H%M")
    wrappers = []
    paths    = []

    logger.info(
        "Entrenando ensemble Transformer | variant=%s | seeds=%d | ticker=%s",
        variant, n_seeds, ticker,
    )

    for seed in range(n_seeds):
        torch.manual_seed(seed * 137)
        np.random.seed(seed * 137)

        model, cfg, device = build_transformer(seq_len, n_features)
        wrapper, _ = train_transformer(
            model, cfg, device,
            X_train, y_train, X_test, y_test,
            ticker=ticker,
            variant=f"{variant}_s{seed}",
            epochs=epochs,
            patience=patience,
            save=False,
        )

        save_path = None
        if save:
            save_path = _ensemble_ts(ticker, variant, seed, ts)
            wrapper.save(save_path)

        wrappers.append(wrapper)
        paths.append(save_path)
        logger.info("Seed %d/%d lista | variant=%s", seed + 1, n_seeds, variant)

    return TransformerEnsembleWrapper(wrappers), paths


# ── Evaluación ─────────────────────────────────────────────────────────────────

def evaluate_transformer(
    wrapper: TransformerWrapper,
    X_test: np.ndarray,
    y_test: np.ndarray,
    ticker: str = None,
) -> None:
    """Evalúa el Transformer sobre el test set y guarda gráfica de predicciones."""
    import matplotlib.pyplot as plt

    ticker   = (ticker or get("data", "ticker")).upper()
    probs    = wrapper.predict(X_test).flatten()
    preds    = (probs >= 0.5).astype(float)
    accuracy = float((preds == y_test).mean())

    logger.info(
        "Evaluación Transformer | ticker=%s | accuracy=%.2f%% | muestras=%d",
        ticker, accuracy * 100, len(y_test),
    )

    plt.figure(figsize=(14, 5))
    plt.plot(y_test, label="Dirección real (1=sube, 0=baja)", alpha=0.6, color="blue")
    plt.plot(probs,  label="Prob. subida (Transformer)", color="red", linestyle="--", alpha=0.8)
    plt.axhline(0.5, color="gray", linestyle=":", linewidth=0.8)
    plt.title(f"{ticker} — Clasificación direccional Transformer | accuracy={accuracy:.1%}")
    plt.legend()
    plt.grid(True)

    output_path = f"data/processed/{ticker}_transformer_predictions.png"
    plt.savefig(output_path)
    plt.close()
    logger.info("Gráfica guardada en %s", output_path)

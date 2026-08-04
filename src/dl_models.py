"""
dl_models.py
============
PyTorch deep learning models for solar power time-series forecasting:
  - LSTM (Long Short-Term Memory)
  - GRU  (Gated Recurrent Unit)

Both models support:
  - Physics-informed loss: MSE + λ * penalty(P_pred > P_phys_max)
  - GPU training (CUDA auto-detect)
  - Sliding-window sequence dataset builder
  - Early stopping & cosine-annealing learning rate scheduler
  - Model checkpointing to results/models/

Usage
-----
    from src.dl_models import SolarSequenceDataset, LSTMForecaster, GRUForecaster, train_dl_model

    dataset = SolarSequenceDataset(df, feature_cols, target_col="AC_POWER", seq_len=16)
    lstm = LSTMForecaster(input_size=len(feature_cols))
    train_dl_model(lstm, dataset, plant_id=1)
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
MODELS_DIR  = RESULTS_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _print_device():
    if DEVICE.type == "cuda":
        print(f"[dl_models] GPU detected: {torch.cuda.get_device_name(0)}")
    else:
        print("[dl_models] No GPU found — training on CPU.")


_print_device()


# ---------------------------------------------------------------------------
# 1. Dataset
# ---------------------------------------------------------------------------

class SolarSequenceDataset(Dataset):
    """
    Sliding-window time-series dataset for sequence-to-one forecasting.

    Each sample is a window of `seq_len` consecutive time steps of features (X),
    and the label is the AC_POWER value at the NEXT step (t + seq_len).

    Parameters
    ----------
    df          : pd.DataFrame (sorted chronologically, single inverter or aggregated)
    feature_cols: list of feature column names
    target_col  : str, default "AC_POWER"
    seq_len     : int, window length in steps (default 16 = 4 hours)
    physics_col : str or None — column with P_AC_phys for physics-informed loss
    scaler      : optional sklearn-compatible scaler for normalising features
    """

    def __init__(
        self,
        df: pd.DataFrame,
        feature_cols: list[str],
        target_col: str = "AC_POWER",
        seq_len: int = 16,
        physics_col: str | None = "P_AC_phys",
        scaler=None,
    ):
        self.seq_len = seq_len
        df = df.dropna(subset=feature_cols + [target_col]).reset_index(drop=True)

        X = df[feature_cols].values.astype(np.float32)
        y = df[target_col].values.astype(np.float32)

        if scaler is not None:
            X = scaler.transform(X)

        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

        if physics_col and physics_col in df.columns:
            self.p_phys = torch.tensor(df[physics_col].values.astype(np.float32), dtype=torch.float32)
        else:
            self.p_phys = None

    def __len__(self):
        return max(0, len(self.X) - self.seq_len)

    def __getitem__(self, idx: int):
        x_seq  = self.X[idx : idx + self.seq_len]          # (seq_len, n_features)
        target = self.y[idx + self.seq_len]                 # scalar
        if self.p_phys is not None:
            phys_ref = self.p_phys[idx + self.seq_len]
        else:
            phys_ref = torch.tensor(float("inf"))
        return x_seq, target, phys_ref


# ---------------------------------------------------------------------------
# 2. Physics-Informed Loss
# ---------------------------------------------------------------------------

class PhysicsInformedLoss(nn.Module):
    """
    Custom loss with physics constraint penalty.

    L_total = MSE(y_pred, y_actual) + lambda * max(0, y_pred - P_phys_max)^2

    The penalty prevents the model from predicting power values exceeding
    the theoretical physical maximum (P_AC_phys from the physics model).

    Parameters
    ----------
    lam : float
        Physics penalty weight λ. Default 0.1.
    """

    def __init__(self, lam: float = 0.1):
        super().__init__()
        self.lam  = lam
        self.mse  = nn.MSELoss()

    def forward(
        self,
        y_pred:   torch.Tensor,
        y_actual: torch.Tensor,
        p_phys:   torch.Tensor,
    ) -> torch.Tensor:
        mse_loss = self.mse(y_pred, y_actual)
        # Physics penalty: penalise exceeding P_phys_max
        excess = torch.clamp(y_pred - p_phys, min=0.0)
        phys_penalty = self.lam * (excess ** 2).mean()
        return mse_loss + phys_penalty


# ---------------------------------------------------------------------------
# 3. LSTM Forecaster
# ---------------------------------------------------------------------------

class LSTMForecaster(nn.Module):
    """
    Multi-layer LSTM for solar power sequence-to-one forecasting.

    Architecture
    ------------
    Input → LSTM(hidden_size, num_layers) → Dropout → FC(hidden_size → 1)

    Parameters
    ----------
    input_size  : int — number of input features
    hidden_size : int — LSTM hidden units (default 128)
    num_layers  : int — stacked LSTM layers (default 2)
    dropout     : float — dropout between LSTM layers (default 0.2)
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.name        = "LSTM"
        self.hidden_size = hidden_size
        self.num_layers  = num_layers

        self.lstm = nn.LSTM(
            input_size  = input_size,
            hidden_size = hidden_size,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, input_size)
        out, _ = self.lstm(x)
        # Take only the last time step
        out    = self.dropout(out[:, -1, :])   # (batch, hidden_size)
        out    = self.fc(out).squeeze(-1)       # (batch,)
        return out


# ---------------------------------------------------------------------------
# 4. GRU Forecaster
# ---------------------------------------------------------------------------

class GRUForecaster(nn.Module):
    """
    Multi-layer GRU for solar power sequence-to-one forecasting.

    Architecture
    ------------
    Input → GRU(hidden_size, num_layers) → Dropout → FC(hidden_size → 1)

    Parameters
    ----------
    input_size  : int — number of input features
    hidden_size : int — GRU hidden units (default 128)
    num_layers  : int — stacked GRU layers (default 2)
    dropout     : float — dropout between GRU layers (default 0.2)
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.name        = "GRU"
        self.hidden_size = hidden_size
        self.num_layers  = num_layers

        self.gru  = nn.GRU(
            input_size  = input_size,
            hidden_size = hidden_size,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        out    = self.dropout(out[:, -1, :])
        out    = self.fc(out).squeeze(-1)
        return out


# ---------------------------------------------------------------------------
# 5. Training loop
# ---------------------------------------------------------------------------

def train_dl_model(
    model: nn.Module,
    train_dataset: SolarSequenceDataset,
    val_dataset:   SolarSequenceDataset | None = None,
    epochs:        int   = 60,
    batch_size:    int   = 256,
    lr:            float = 1e-3,
    weight_decay:  float = 1e-4,
    physics_lam:   float = 0.1,
    patience:      int   = 10,
    plant_id:      int   = 1,
    save_best:     bool  = True,
) -> tuple[nn.Module, dict]:
    """
    Full training loop with physics-informed loss, early stopping, and cosine LR.

    Parameters
    ----------
    model         : LSTMForecaster or GRUForecaster
    train_dataset : SolarSequenceDataset
    val_dataset   : SolarSequenceDataset, optional (used for early stopping)
    epochs        : int
    batch_size    : int
    lr            : float — initial learning rate
    weight_decay  : float — AdamW weight decay
    physics_lam   : float — physics penalty weight λ
    patience      : int   — early stopping patience (epochs without improvement)
    plant_id      : int
    save_best     : bool  — save best checkpoint

    Returns
    -------
    (model, history) where history = dict with train_loss / val_loss lists.
    """
    model = model.to(DEVICE)
    criterion = PhysicsInformedLoss(lam=physics_lam)
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=epochs)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False, num_workers=0) \
                   if val_dataset else None

    history      = {"train_loss": [], "val_loss": []}
    best_val     = float("inf")
    no_improve   = 0
    best_ckpt    = MODELS_DIR / f"plant{plant_id}_{model.name.lower()}_best.pt"

    print(f"\n[{model.name}] Training on {DEVICE} — Plant {plant_id}")
    print(f"  Epochs={epochs}, BS={batch_size}, LR={lr}, λ={physics_lam}")

    for epoch in range(1, epochs + 1):
        # ---- Train ----
        model.train()
        train_loss = 0.0
        for x_batch, y_batch, p_phys_batch in train_loader:
            x_batch     = x_batch.to(DEVICE)
            y_batch     = y_batch.to(DEVICE)
            p_phys_batch = p_phys_batch.to(DEVICE)

            optimiser.zero_grad()
            y_pred = model(x_batch)
            loss   = criterion(y_pred, y_batch, p_phys_batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimiser.step()
            train_loss += loss.item() * len(y_batch)

        train_loss /= len(train_dataset)
        scheduler.step()
        history["train_loss"].append(train_loss)

        # ---- Validate ----
        if val_loader:
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for x_batch, y_batch, p_phys_batch in val_loader:
                    x_batch      = x_batch.to(DEVICE)
                    y_batch      = y_batch.to(DEVICE)
                    p_phys_batch = p_phys_batch.to(DEVICE)
                    y_pred = model(x_batch)
                    loss   = criterion(y_pred, y_batch, p_phys_batch)
                    val_loss += loss.item() * len(y_batch)
            val_loss /= len(val_dataset)
            history["val_loss"].append(val_loss)

            if val_loss < best_val:
                best_val    = val_loss
                no_improve  = 0
                if save_best:
                    torch.save(model.state_dict(), best_ckpt)
            else:
                no_improve += 1

            if epoch % 10 == 0 or epoch == 1:
                print(f"  Epoch {epoch:3d}/{epochs} | Train: {train_loss:.4f} | Val: {val_loss:.4f} "
                      f"| Best: {best_val:.4f} | No-imp: {no_improve}/{patience}")

            if no_improve >= patience:
                print(f"  [EarlyStopping] Triggered at epoch {epoch}.")
                break
        else:
            if epoch % 10 == 0 or epoch == 1:
                print(f"  Epoch {epoch:3d}/{epochs} | Train: {train_loss:.4f}")

    # Load best weights if saved
    if save_best and val_loader and best_ckpt.exists():
        model.load_state_dict(torch.load(best_ckpt, map_location=DEVICE))
        print(f"  [Best model loaded from {best_ckpt}]")

    return model, history


# ---------------------------------------------------------------------------
# 6. Inference
# ---------------------------------------------------------------------------

@torch.no_grad()
def predict_dl(model: nn.Module, dataset: SolarSequenceDataset, batch_size: int = 512) -> np.ndarray:
    """
    Run inference over a SolarSequenceDataset.

    Returns
    -------
    np.ndarray of shape (N,) with predicted AC power values.
    """
    model = model.to(DEVICE)
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    preds  = []
    for x_batch, _, _ in loader:
        y_pred = model(x_batch.to(DEVICE)).cpu().numpy()
        preds.append(y_pred)
    return np.concatenate(preds)


# ---------------------------------------------------------------------------
# 7. Metrics (reuse from ml_models)
# ---------------------------------------------------------------------------

def evaluate_dl(
    model: nn.Module,
    dataset: SolarSequenceDataset,
    model_name: str = "DL",
) -> dict:
    """Compute RMSE/MAE/MAPE/R² for a DL model on a given dataset."""
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    y_pred = predict_dl(model, dataset)
    y_true = dataset.y[dataset.seq_len:].numpy()   # align with window offset

    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae  = float(mean_absolute_error(y_true, y_pred))
    r2   = float(r2_score(y_true, y_pred))
    mask = y_true != 0
    mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100) if mask.sum() > 0 else float("nan")

    metrics = {"model": model_name, "RMSE": rmse, "MAE": mae, "MAPE": mape, "R2": r2}
    print(f"  {'Model':<18}: {model_name}")
    print(f"  {'RMSE':<18}: {rmse:.4f}")
    print(f"  {'MAE':<18}: {mae:.4f}")
    print(f"  {'MAPE (%)':<18}: {mape:.2f}")
    print(f"  {'R²':<18}: {r2:.4f}")
    return metrics


if __name__ == "__main__":
    from sklearn.preprocessing import StandardScaler
    from src.preprocessing import load_and_merge, get_feature_columns, train_test_split_temporal
    from src.physics_model import compute_physics_reference

    df = load_and_merge(1)
    df = compute_physics_reference(df, plant_id=1)

    feat_cols = get_feature_columns(df)
    train_df, test_df = train_test_split_temporal(df)

    scaler = StandardScaler()
    scaler.fit(train_df[feat_cols].fillna(0))

    train_set = SolarSequenceDataset(train_df, feat_cols, scaler=scaler)
    test_set  = SolarSequenceDataset(test_df,  feat_cols, scaler=scaler)

    # LSTM
    lstm = LSTMForecaster(input_size=len(feat_cols))
    lstm, hist = train_dl_model(lstm, train_set, test_set, epochs=30, plant_id=1)
    evaluate_dl(lstm, test_set, model_name="LSTM")

    # GRU
    gru = GRUForecaster(input_size=len(feat_cols))
    gru, hist = train_dl_model(gru, train_set, test_set, epochs=30, plant_id=1)
    evaluate_dl(gru, test_set, model_name="GRU")

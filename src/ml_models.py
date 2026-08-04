"""
ml_models.py
============
Classical tree-based ML models for solar AC power forecasting:
  - XGBoost
  - LightGBM
  - Random Forest

All models share a common BaseForecaster interface:
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    metrics = model.evaluate(X_test, y_test)

Trained models are persisted with joblib to results/models/.

Usage
-----
    from src.ml_models import XGBoostForecaster, LightGBMForecaster, RandomForestForecaster
    from src.preprocessing import load_and_merge, get_feature_columns, train_test_split_temporal

    df = load_and_merge(1)
    feat_cols = get_feature_columns(df)
    train, test = train_test_split_temporal(df)

    model = XGBoostForecaster()
    model.fit(train[feat_cols], train["AC_POWER"])
    metrics = model.evaluate(test[feat_cols], test["AC_POWER"])
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False
    print("[ml_models] XGBoost not found. Install: pip install xgboost")

try:
    import lightgbm as lgb
    LGB_AVAILABLE = True
except ImportError:
    LGB_AVAILABLE = False
    print("[ml_models] LightGBM not found. Install: pip install lightgbm")


RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
MODELS_DIR  = RESULTS_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Metrics helper
# ---------------------------------------------------------------------------

def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, model_name: str = "") -> dict:
    """Compute RMSE, MAE, MAPE, R² for regression output."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)

    # MAPE — exclude zero actuals
    mask = y_true != 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100 if mask.sum() > 0 else np.nan

    metrics = {"model": model_name, "RMSE": rmse, "MAE": mae, "MAPE": mape, "R2": r2}
    return metrics


def print_metrics(metrics: dict) -> None:
    print(f"  {'Model':<18}: {metrics.get('model', 'N/A')}")
    print(f"  {'RMSE':<18}: {metrics['RMSE']:.4f}")
    print(f"  {'MAE':<18}: {metrics['MAE']:.4f}")
    print(f"  {'MAPE (%)':<18}: {metrics['MAPE']:.2f}")
    print(f"  {'R²':<18}: {metrics['R2']:.4f}")


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------

class BaseForecaster:
    """Common interface for all ML forecasting models."""

    name: str = "BaseForecaster"
    model = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "BaseForecaster":
        raise NotImplementedError

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model not trained. Call fit() first.")
        return self.model.predict(X)

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series, verbose: bool = True) -> dict:
        y_pred = self.predict(X_test)
        metrics = _compute_metrics(y_test.values, y_pred, model_name=self.name)
        if verbose:
            print_metrics(metrics)
        return metrics

    def save(self, path: str | Path = None) -> Path:
        if path is None:
            path = MODELS_DIR / f"{self.name.lower().replace(' ', '_')}.joblib"
        joblib.dump(self.model, path)
        print(f"[{self.name}] Model saved -> {path}")
        return Path(path)

    def load(self, path: str | Path) -> "BaseForecaster":
        self.model = joblib.load(path)
        print(f"[{self.name}] Model loaded from {path}")
        return self

    def feature_importances(self, feature_names: list[str]) -> pd.Series:
        """Return feature importances as a named Series (if supported)."""
        if hasattr(self.model, "feature_importances_"):
            return pd.Series(self.model.feature_importances_, index=feature_names).sort_values(ascending=False)
        raise NotImplementedError(f"{self.name} does not expose feature_importances_")


# ---------------------------------------------------------------------------
# XGBoost
# ---------------------------------------------------------------------------

class XGBoostForecaster(BaseForecaster):
    """
    XGBoost regressor tuned for solar power forecasting.

    Default hyperparameters are set for the ~34-day 15-minute dataset.
    Pass kwargs to override any XGBoost parameter.
    """

    name = "XGBoost"

    def __init__(self, **kwargs):
        if not XGB_AVAILABLE:
            raise ImportError("xgboost is not installed.")
        defaults = dict(
            n_estimators   = 800,
            max_depth      = 7,
            learning_rate  = 0.05,
            subsample      = 0.8,
            colsample_bytree = 0.8,
            min_child_weight = 3,
            reg_alpha      = 0.1,
            reg_lambda     = 1.0,
            objective      = "reg:squarederror",
            tree_method    = "hist",
            n_jobs         = -1,
            random_state   = 42,
            verbosity      = 0,
        )
        defaults.update(kwargs)
        self.model = xgb.XGBRegressor(**defaults)

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series,
            X_val: pd.DataFrame = None, y_val: pd.Series = None) -> "XGBoostForecaster":
        t0 = time.time()
        eval_set = [(X_train, y_train)]
        if X_val is not None and y_val is not None:
            eval_set.append((X_val, y_val))

        self.model.fit(
            X_train, y_train,
            eval_set  = eval_set,
            verbose   = False,
        )
        print(f"[XGBoost] Trained in {time.time() - t0:.1f}s")
        return self


# ---------------------------------------------------------------------------
# LightGBM
# ---------------------------------------------------------------------------

class LightGBMForecaster(BaseForecaster):
    """
    LightGBM regressor — fast gradient boosting baseline.
    """

    name = "LightGBM"

    def __init__(self, **kwargs):
        if not LGB_AVAILABLE:
            raise ImportError("lightgbm is not installed.")
        defaults = dict(
            n_estimators    = 800,
            max_depth       = 7,
            learning_rate   = 0.05,
            num_leaves      = 63,
            subsample       = 0.8,
            colsample_bytree = 0.8,
            min_child_samples = 10,
            reg_alpha       = 0.1,
            reg_lambda      = 1.0,
            n_jobs          = -1,
            random_state    = 42,
            verbose         = -1,
        )
        defaults.update(kwargs)
        self.model = lgb.LGBMRegressor(**defaults)

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series,
            X_val: pd.DataFrame = None, y_val: pd.Series = None) -> "LightGBMForecaster":
        t0 = time.time()
        callbacks = [lgb.early_stopping(50, verbose=False), lgb.log_evaluation(period=-1)]
        if X_val is not None and y_val is not None:
            self.model.fit(
                X_train, y_train,
                eval_set       = [(X_val, y_val)],
                callbacks      = callbacks,
            )
        else:
            self.model.fit(X_train, y_train)
        print(f"[LightGBM] Trained in {time.time() - t0:.1f}s")
        return self


# ---------------------------------------------------------------------------
# Random Forest
# ---------------------------------------------------------------------------

class RandomForestForecaster(BaseForecaster):
    """
    Random Forest regressor — ensemble baseline with out-of-bag error.
    """

    name = "Random Forest"

    def __init__(self, **kwargs):
        defaults = dict(
            n_estimators = 300,
            max_depth    = None,
            max_features = "sqrt",
            min_samples_split = 5,
            oob_score    = True,
            n_jobs       = -1,
            random_state = 42,
        )
        defaults.update(kwargs)
        self.model = RandomForestRegressor(**defaults)

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "RandomForestForecaster":
        t0 = time.time()
        self.model.fit(X_train, y_train)
        oob = self.model.oob_score_ if self.model.oob_score else "N/A"
        print(f"[RandomForest] Trained in {time.time() - t0:.1f}s  |  OOB R²: {oob:.4f}")
        return self


# ---------------------------------------------------------------------------
# Benchmarking helper
# ---------------------------------------------------------------------------

def benchmark_all(
    train_df: pd.DataFrame,
    test_df:  pd.DataFrame,
    feature_cols: list[str],
    target_col: str = "AC_POWER",
    plant_id: int = 1,
    save_models: bool = True,
) -> pd.DataFrame:
    """
    Train & evaluate all three ML models in sequence and return a comparison table.

    Parameters
    ----------
    train_df, test_df : pd.DataFrame
        Chronologically split dataframes.
    feature_cols : list[str]
        Feature column names.
    target_col : str
        Target variable (default "AC_POWER").
    plant_id : int
        Used for saving model artefacts.
    save_models : bool
        If True, saves each trained model to results/models/.

    Returns
    -------
    pd.DataFrame
        Rows = models, columns = RMSE, MAE, MAPE, R².
    """
    X_train = train_df[feature_cols].fillna(0)
    y_train = train_df[target_col]
    X_test  = test_df[feature_cols].fillna(0)
    y_test  = test_df[target_col]

    models = [XGBoostForecaster(), LightGBMForecaster(), RandomForestForecaster()]
    all_metrics = []

    for model in models:
        print(f"\n{'='*50}")
        print(f" Training {model.name} — Plant {plant_id}")
        print(f"{'='*50}")
        model.fit(X_train, y_train)
        metrics = model.evaluate(X_test, y_test, verbose=True)
        all_metrics.append(metrics)
        if save_models:
            model.save(MODELS_DIR / f"plant{plant_id}_{model.name.lower().replace(' ','_')}.joblib")

    results = pd.DataFrame(all_metrics).set_index("model")
    print(f"\n{'='*50}")
    print("  Model Comparison Table")
    print(results.to_string())
    print(f"{'='*50}\n")
    return results


if __name__ == "__main__":
    from src.preprocessing import load_and_merge, get_feature_columns, train_test_split_temporal

    for pid in [1, 2]:
        df = load_and_merge(pid)
        feat_cols = get_feature_columns(df)
        train, test = train_test_split_temporal(df)
        results = benchmark_all(train, test, feat_cols, plant_id=pid)

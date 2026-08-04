"""
explainability.py
=================
Explainable AI (SHAP) framework for Q1 journal publication figures.

Supports
--------
- TreeExplainer  for XGBoost / LightGBM / Random Forest
- DeepExplainer  for PyTorch LSTM / GRU (uses background samples)

Generates
---------
1. Summary Plot         — global feature ranking beeswarm
2. Dependence Plot      — non-linear interaction of top features
3. Waterfall / Bar Plot — single-sample local explanation (abnormal event)
4. Feature importance comparison table (CSV)

Usage
-----
    from src.explainability import SHAPExplainer
    shap_exp = SHAPExplainer(model=xgb_model, X=X_test, feature_names=feat_cols)
    shap_exp.compute_shap_values()
    shap_exp.plot_summary(plant_id=1)
    shap_exp.plot_dependence("IRRADIATION", plant_id=1)
    shap_exp.plot_waterfall(sample_idx=0, plant_id=1)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("[explainability] SHAP not found. Install: pip install shap")

import torch
import torch.nn as nn

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR  = RESULTS_DIR / "tables"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

PLOT_DPI = 300   # Publication-quality DPI


# ---------------------------------------------------------------------------
# Helper: detect model type
# ---------------------------------------------------------------------------

def _is_tree_model(model) -> bool:
    try:
        import xgboost as xgb
        import lightgbm as lgb
        from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
        return isinstance(model, (xgb.XGBRegressor, lgb.LGBMRegressor,
                                  RandomForestRegressor, GradientBoostingRegressor))
    except ImportError:
        from sklearn.ensemble import RandomForestRegressor
        return isinstance(model, RandomForestRegressor)


def _is_pytorch_model(model) -> bool:
    return isinstance(model, nn.Module)


# ---------------------------------------------------------------------------
# Main SHAPExplainer class
# ---------------------------------------------------------------------------

class SHAPExplainer:
    """
    Unified SHAP explainability wrapper for tree-based and deep learning models.

    Parameters
    ----------
    model        : trained model (XGBRegressor, LGBMRegressor, RandomForestRegressor,
                   LSTMForecaster, or GRUForecaster)
    X            : pd.DataFrame or np.ndarray — feature matrix (test set)
    feature_names: list[str] — feature column names (required for DL models)
    background   : pd.DataFrame or np.ndarray, optional
                   Background dataset for DeepExplainer (DL models).
                   If None, 100 random samples from X are used.
    max_display  : int — max features to show in summary/dependence plots
    """

    def __init__(
        self,
        model,
        X:              pd.DataFrame | np.ndarray,
        feature_names:  list[str] = None,
        background:     pd.DataFrame | np.ndarray = None,
        max_display:    int = 15,
    ):
        if not SHAP_AVAILABLE:
            raise ImportError("shap is not installed. Run: pip install shap")

        self.model         = model
        self.X             = X if isinstance(X, np.ndarray) else X.values.astype(np.float32)
        self.feature_names = feature_names if feature_names else [f"f{i}" for i in range(self.X.shape[1])]
        self.max_display   = max_display
        self.shap_values   = None
        self.explainer     = None

        # Background for DL explainer
        if background is not None:
            self.background = background if isinstance(background, np.ndarray) else background.values.astype(np.float32)
        else:
            n_bg = min(100, len(self.X))
            idx  = np.random.choice(len(self.X), n_bg, replace=False)
            self.background = self.X[idx]

    # -----------------------------------------------------------------------
    # 1. Compute SHAP values
    # -----------------------------------------------------------------------

    def compute_shap_values(self) -> np.ndarray:
        """
        Compute SHAP values using the appropriate explainer for the model type.

        Returns
        -------
        np.ndarray of shape (n_samples, n_features)
        """
        if _is_tree_model(self.model):
            print("[SHAP] Using TreeExplainer...")
            self.explainer   = shap.TreeExplainer(self.model)
            self.shap_values = self.explainer.shap_values(self.X)

        elif _is_pytorch_model(self.model):
            print("[SHAP] Using DeepExplainer for PyTorch model...")
            # For sequence models, we need to adapt: use last time step only for SHAP
            device = next(self.model.parameters()).device

            # Wrap model for 2D input (SHAP passes (batch, n_features))
            class _Wrapper(nn.Module):
                def __init__(self, inner, seq_len=16):
                    super().__init__()
                    self.inner   = inner
                    self.seq_len = seq_len
                def forward(self, x):
                    # x: (batch, n_features) → expand to (batch, seq_len, n_features)
                    x_seq = x.unsqueeze(1).repeat(1, self.seq_len, 1)
                    return self.inner(x_seq).unsqueeze(-1)

            seq_len = 16
            wrapper = _Wrapper(self.model, seq_len).to(device)
            bg = torch.tensor(self.background, dtype=torch.float32).to(device)
            X_tensor = torch.tensor(self.X, dtype=torch.float32).to(device)

            self.explainer   = shap.DeepExplainer(wrapper, bg)
            self.shap_values = self.explainer.shap_values(X_tensor[:200])  # limit for memory
            self.shap_values = np.array(self.shap_values).squeeze()

        else:
            print("[SHAP] Using KernelExplainer (fallback)...")
            self.explainer   = shap.KernelExplainer(self.model.predict, shap.sample(self.X, 100))
            self.shap_values = self.explainer.shap_values(self.X[:500])

        print(f"[SHAP] Values computed. Shape: {np.array(self.shap_values).shape}")
        return self.shap_values

    # -----------------------------------------------------------------------
    # 2. Summary (beeswarm) plot
    # -----------------------------------------------------------------------

    def plot_summary(self, plant_id: int = 1, model_name: str = "Model", save: bool = True):
        """
        SHAP summary beeswarm plot — global feature importance ranking.
        Each dot = one sample, x-axis = SHAP value, color = feature magnitude.
        """
        if self.shap_values is None:
            self.compute_shap_values()

        fig = plt.figure(figsize=(10, 7))
        shap.summary_plot(
            self.shap_values,
            self.X,
            feature_names = self.feature_names,
            max_display   = self.max_display,
            show          = False,
        )
        plt.title(f"SHAP Summary — {model_name} | Plant {plant_id}",
                  fontsize=13, fontweight="bold", pad=15)
        plt.tight_layout()
        if save:
            path = FIGURES_DIR / f"plant{plant_id}_{model_name.lower().replace(' ','_')}_shap_summary.png"
            plt.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
            print(f"[SHAP] Summary plot saved → {path}")
        plt.show()
        plt.close()

    # -----------------------------------------------------------------------
    # 3. Dependence plot
    # -----------------------------------------------------------------------

    def plot_dependence(
        self,
        feature: str,
        interaction_feature: str = "auto",
        plant_id: int = 1,
        model_name: str = "Model",
        save: bool = True,
    ):
        """
        SHAP dependence plot for a specific feature — shows non-linear effect.
        Colour-codes by interaction feature.

        Parameters
        ----------
        feature              : str  — primary feature name
        interaction_feature  : str  — feature used for colouring (default auto)
        """
        if self.shap_values is None:
            self.compute_shap_values()

        if feature not in self.feature_names:
            print(f"[SHAP] Feature '{feature}' not in feature_names. Skipping dependence plot.")
            return

        feat_idx = self.feature_names.index(feature)

        fig = plt.figure(figsize=(8, 5))
        shap.dependence_plot(
            feat_idx,
            self.shap_values,
            self.X,
            feature_names = self.feature_names,
            interaction_index = interaction_feature,
            show = False,
        )
        plt.title(f"SHAP Dependence: {feature} | {model_name} | Plant {plant_id}",
                  fontsize=12, fontweight="bold")
        plt.tight_layout()
        if save:
            safe_feat = feature.lower().replace(" ", "_")
            path = FIGURES_DIR / f"plant{plant_id}_{model_name.lower().replace(' ','_')}_shap_dep_{safe_feat}.png"
            plt.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
            print(f"[SHAP] Dependence plot saved → {path}")
        plt.show()
        plt.close()

    # -----------------------------------------------------------------------
    # 4. Waterfall plot (local explanation for one sample)
    # -----------------------------------------------------------------------

    def plot_waterfall(
        self,
        sample_idx: int = 0,
        plant_id:   int = 1,
        model_name: str = "Model",
        save:       bool = True,
    ):
        """
        SHAP waterfall plot explaining prediction for a single sample.
        Ideal for diagnosing individual abnormal operational events.

        Parameters
        ----------
        sample_idx : int — row index in X to explain
        """
        if self.shap_values is None:
            self.compute_shap_values()

        # Build SHAP Explanation object
        expected_value = (
            self.explainer.expected_value[0]
            if isinstance(self.explainer.expected_value, (list, np.ndarray))
            else self.explainer.expected_value
        )

        exp = shap.Explanation(
            values       = self.shap_values[sample_idx],
            base_values  = float(expected_value),
            data         = self.X[sample_idx],
            feature_names = self.feature_names,
        )

        fig = plt.figure(figsize=(9, 6))
        shap.waterfall_plot(exp, max_display=self.max_display, show=False)
        plt.title(f"SHAP Waterfall — Sample {sample_idx} | {model_name} | Plant {plant_id}",
                  fontsize=11, fontweight="bold")
        plt.tight_layout()
        if save:
            path = FIGURES_DIR / f"plant{plant_id}_{model_name.lower().replace(' ','_')}_shap_waterfall_{sample_idx}.png"
            plt.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
            print(f"[SHAP] Waterfall plot saved → {path}")
        plt.show()
        plt.close()

    # -----------------------------------------------------------------------
    # 5. Feature importance table
    # -----------------------------------------------------------------------

    def feature_importance_table(self, plant_id: int = 1, model_name: str = "Model", save: bool = True) -> pd.DataFrame:
        """
        Compute mean absolute SHAP values per feature and return as a DataFrame.

        Returns
        -------
        pd.DataFrame with columns: feature, mean_abs_shap (sorted descending)
        """
        if self.shap_values is None:
            self.compute_shap_values()

        mean_abs = np.abs(self.shap_values).mean(axis=0)
        fi = pd.DataFrame({
            "feature":       self.feature_names,
            "mean_abs_shap": mean_abs,
        }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

        print(f"\n[SHAP] Top-10 features — {model_name} | Plant {plant_id}")
        print(fi.head(10).to_string(index=False))

        if save:
            path = TABLES_DIR / f"plant{plant_id}_{model_name.lower().replace(' ','_')}_shap_importance.csv"
            fi.to_csv(path, index=False)
            print(f"[SHAP] Importance table saved → {path}")

        return fi

    # -----------------------------------------------------------------------
    # 6. Full SHAP suite
    # -----------------------------------------------------------------------

    def run_full_analysis(
        self,
        plant_id:    int = 1,
        model_name:  str = "Model",
        top_features: list[str] = None,
    ):
        """
        Compute SHAP values and generate all standard plots in sequence.

        Parameters
        ----------
        top_features : list of feature names to produce dependence plots for.
                       Defaults to ['IRRADIATION', 'MODULE_TEMPERATURE', 'AMBIENT_TEMPERATURE'].
        """
        print(f"\n{'='*55}")
        print(f"  SHAP Full Analysis — {model_name} | Plant {plant_id}")
        print(f"{'='*55}")

        self.compute_shap_values()
        self.plot_summary(plant_id=plant_id, model_name=model_name)
        self.feature_importance_table(plant_id=plant_id, model_name=model_name)

        if top_features is None:
            top_features = [f for f in ["IRRADIATION", "MODULE_TEMPERATURE", "AMBIENT_TEMPERATURE"]
                            if f in self.feature_names]

        for feat in top_features[:3]:
            self.plot_dependence(feat, plant_id=plant_id, model_name=model_name)

        # Waterfall for sample 0 (first test point)
        self.plot_waterfall(sample_idx=0, plant_id=plant_id, model_name=model_name)

        print("[SHAP] Full analysis complete.\n")


if __name__ == "__main__":
    from sklearn.preprocessing import StandardScaler
    from src.preprocessing import load_and_merge, get_feature_columns, train_test_split_temporal
    from src.physics_model import compute_physics_reference
    from src.ml_models import XGBoostForecaster

    df = load_and_merge(1)
    df = compute_physics_reference(df, plant_id=1)
    feat_cols = get_feature_columns(df)
    train, test = train_test_split_temporal(df)

    X_train = train[feat_cols].fillna(0)
    y_train = train["AC_POWER"]
    X_test  = test[feat_cols].fillna(0)

    xgb_model = XGBoostForecaster()
    xgb_model.fit(X_train, y_train)

    explainer = SHAPExplainer(xgb_model.model, X_test, feature_names=feat_cols)
    explainer.run_full_analysis(plant_id=1, model_name="XGBoost")

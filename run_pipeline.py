"""
run_pipeline.py
===============
Master script — runs the entire solar digital twin pipeline end-to-end
for both Plant 1 and Plant 2.

Steps executed
--------------
1. Data preprocessing & feature engineering
2. Physics model calibration
3. ML model training & evaluation (XGBoost, LightGBM, RF)
4. DL model training & evaluation (LSTM, GRU on GPU)
5. Digital Twin residual analysis & fault classification
6. SHAP explainability figures

Usage
-----
    # Activate the virtual environment first:
    venv\\Scripts\\activate

    # Run the full pipeline:
    python run_pipeline.py

    # Run for one plant only:
    python run_pipeline.py --plant 1

    # Skip DL training (much faster):
    python run_pipeline.py --skip-dl
"""

import argparse
import time
from pathlib import Path

# ── CLI args ──────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Solar Digital Twin Pipeline")
parser.add_argument("--plant",   type=int, choices=[1, 2], default=None,
                    help="Run for a single plant (1 or 2). Default: both.")
parser.add_argument("--skip-dl", action="store_true",
                    help="Skip LSTM/GRU training (quicker run).")
parser.add_argument("--skip-shap", action="store_true",
                    help="Skip SHAP analysis.")
parser.add_argument("--epochs", type=int, default=60,
                    help="DL training epochs (default 60).")
args = parser.parse_args()

PLANT_IDS = [args.plant] if args.plant else [1, 2]
DATA_DIR  = str(Path(__file__).parent)

print("=" * 60)
print("  Physics-Informed Digital Twin — Solar Power Pipeline")
print("=" * 60)

from sklearn.preprocessing import StandardScaler

from src.preprocessing   import load_and_merge, get_feature_columns, train_test_split_temporal
from src.physics_model   import compute_physics_reference
from src.ml_models       import benchmark_all
from src.digital_twin    import DigitalTwin
from src.explainability  import SHAPExplainer

if not args.skip_dl:
    from src.dl_models import (SolarSequenceDataset, LSTMForecaster, GRUForecaster,
                                train_dl_model, evaluate_dl)

import pandas as pd

all_results = {}

for pid in PLANT_IDS:
    t_start = time.time()
    print(f"\n{'='*60}")
    print(f"  PLANT {pid}")
    print(f"{'='*60}")

    # ── Step 1: Preprocessing ────────────────────────────────────────────────
    print("\n[1/5] Preprocessing...")
    df = load_and_merge(pid, data_dir=DATA_DIR)

    # ── Step 2: Physics Model ────────────────────────────────────────────────
    print("\n[2/5] Physics model calibration...")
    df = compute_physics_reference(df, plant_id=pid)

    feat_cols = get_feature_columns(df)
    print(f"  Feature columns ({len(feat_cols)}): {feat_cols[:5]} ...")
    train_df, test_df = train_test_split_temporal(df)

    # ── Step 3: ML Models ────────────────────────────────────────────────────
    print("\n[3/5] Classical ML models...")
    ml_results = benchmark_all(train_df, test_df, feat_cols, plant_id=pid)
    all_results[f"plant{pid}_ml"] = ml_results

    # ── Step 4: DL Models ────────────────────────────────────────────────────
    if not args.skip_dl:
        print("\n[4/5] Deep learning models (LSTM & GRU)...")
        scaler = StandardScaler()
        scaler.fit(train_df[feat_cols].fillna(0))

        train_ds = SolarSequenceDataset(train_df, feat_cols, scaler=scaler, seq_len=16)
        test_ds  = SolarSequenceDataset(test_df,  feat_cols, scaler=scaler, seq_len=16)

        dl_records = []
        for ModelClass in [LSTMForecaster, GRUForecaster]:
            model = ModelClass(input_size=len(feat_cols))
            model, _ = train_dl_model(
                model, train_ds, test_ds,
                epochs=args.epochs, batch_size=256, plant_id=pid
            )
            m = evaluate_dl(model, test_ds, model_name=model.name)
            dl_records.append(m)

        dl_results = pd.DataFrame(dl_records).set_index("model")
        all_results[f"plant{pid}_dl"] = dl_results
    else:
        print("\n[4/5] DL models skipped (--skip-dl).")

    # ── Step 5: Digital Twin ─────────────────────────────────────────────────
    print("\n[5/5] Digital Twin diagnostics & Predictive Health Auditing...")
    dt = DigitalTwin(df)
    df_flagged = dt.run_diagnostics()
    dt.summary_report(plant_id=pid)
    dt.compute_health_index(plant_id=pid)
    dt.estimate_rul(plant_id=pid)
    dt.generate_maintenance_recommendations(plant_id=pid)
    dt.plot_fault_distribution(plant_id=pid)
    dt.plot_residuals(plant_id=pid)

    # ── Closed-Loop Adaptive Digital Twin ─────────────────────────────────────
    print("\n[5.1/5] Self-Learning Adaptive Closed-Loop Digital Twin...")
    from src.adaptive_digital_twin import AdaptiveDigitalTwin
    adt = AdaptiveDigitalTwin(df)
    adt.run_adaptive_loop(plant_id=pid)

    # ── Step 6: SHAP ─────────────────────────────────────────────────────────
    if not args.skip_shap:
        print("\n[6/6] SHAP explainability...")
        from src.ml_models import XGBoostForecaster
        xgb = XGBoostForecaster()
        xgb.fit(train_df[feat_cols].fillna(0), train_df["AC_POWER"])

        shap_exp = SHAPExplainer(
            model         = xgb.model,
            X             = test_df[feat_cols].fillna(0),
            feature_names = feat_cols,
        )
        shap_exp.run_full_analysis(plant_id=pid, model_name="XGBoost")
    else:
        print("\n[6/6] SHAP skipped (--skip-shap).")

    elapsed = time.time() - t_start
    print(f"\n✅ Plant {pid} pipeline complete in {elapsed/60:.1f} min")

# ── Final Combined Summary ────────────────────────────────────────────────────
print("\n" + "="*60)
print("  ALL DONE — Summary of Results")
print("="*60)
for key, df in all_results.items():
    print(f"\n{key}:")
    print(df.to_string())

print("\nResults saved to:")
print("  📊 results/figures/  — All plots")
print("  📋 results/tables/   — Metrics & SHAP tables")
print("  🧠 results/models/   — Trained model checkpoints")

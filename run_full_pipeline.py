"""
run_full_pipeline.py
====================
Runs the complete static + adaptive digital twin pipeline for both plants,
generating all Health Index, RUL, Maintenance, and Adaptive plots/CSVs.
"""
from src.preprocessing import load_and_merge
from src.physics_model import compute_physics_reference
from src.digital_twin import DigitalTwin
from src.adaptive_digital_twin import AdaptiveDigitalTwin

print("=== Running Full Digital Twin Pipeline ===")

for pid in [1, 2]:
    print(f"\n{'='*50}")
    print(f"Plant {pid} Processing")
    print(f"{'='*50}")

    # ── Static Digital Twin ──────────────────────────────
    df = load_and_merge(pid)
    df = compute_physics_reference(df, plant_id=pid)

    dt = DigitalTwin(df)
    df_flagged = dt.run_diagnostics()
    summary    = dt.summary_report(plant_id=pid)
    hi_df      = dt.compute_health_index(plant_id=pid)
    rul_df     = dt.estimate_rul(plant_id=pid)
    maint_df   = dt.generate_maintenance_recommendations(plant_id=pid)
    dt.plot_fault_distribution(plant_id=pid)
    dt.plot_residuals(plant_id=pid)

    # ── Adaptive Digital Twin ────────────────────────────
    df2 = load_and_merge(pid)
    df2 = compute_physics_reference(df2, plant_id=pid)

    adt = AdaptiveDigitalTwin(df2)
    res = adt.run_adaptive_loop(plant_id=pid)

    rmse_red = res["rmse_reduction_pct"]
    mae_red  = res["mae_reduction_pct"]
    print(f"\n[Plant {pid}] Adaptive RMSE Reduction : {rmse_red:.2f}%")
    print(f"[Plant {pid}] Adaptive MAE  Reduction : {mae_red:.2f}%")

print("\n=== All Pipeline Outputs Generated Successfully ===")

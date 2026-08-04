"""
digital_twin.py
===============
Physics-Informed Digital Twin Engine for continuous health auditing
of a solar PV plant.

Core computation
----------------
    R(t) = P_expected(t) - P_actual(t)

Where P_expected comes from the physics model (or a trained ML model),
and P_actual is the measured AC_POWER.

Five fault states are detected using rule-based residual classification:
    1. Normal Operation     |R| ≤ 3σ
    2. Soiling / Dust       R > δ_soiling  during high irradiance
    3. Partial Shading      Transient spike in R for a specific inverter
    4. Inverter Failure     P_actual ≈ 0 while G > threshold
    5. Panel Degradation    Monotonic upward drift in weekly rolling mean R̄(t)

Usage
-----
    from src.digital_twin import DigitalTwin
    dt = DigitalTwin(df)
    df_flagged = dt.run_diagnostics()
    dt.summary_report()
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

RESULTS_DIR  = Path(__file__).resolve().parent.parent / "results"
FIGURES_DIR  = RESULTS_DIR / "figures"
TABLES_DIR   = RESULTS_DIR / "tables"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

# ── Fault thresholds (can be overridden via DigitalTwin constructor) ──────────
DEFAULT_IRRADIATION_TRIP_THRESHOLD  = 200.0   # W/m² — min irradiance for inverter-trip fault
DEFAULT_IRRADIATION_SOILING_MIN     = 600.0   # W/m² — irradiance floor for soiling detection
DEFAULT_SOILING_RESIDUAL_FACTOR     = 0.15    # fraction of median P_AC_phys
DEFAULT_SHADING_SPIKE_SIGMA         = 4.0     # σ above global residual std → shading transient
DEFAULT_DEGRADATION_WINDOW_DAYS     = 7       # rolling window for degradation trend
DEFAULT_DEGRADATION_SLOPE_THRESHOLD = 0.01    # rising weekly residual slope → degradation
INVERTER_FAILURE_POWER_THRESHOLD    = 5.0     # W  — "effectively zero" AC power


class DigitalTwin:
    """
    Physics-Informed Digital Twin for continuous PV plant health auditing.

    Parameters
    ----------
    df : pd.DataFrame
        Merged dataframe containing at minimum:
          - DATE_TIME, SOURCE_KEY (inverter ID)
          - AC_POWER  (measured actual)
          - P_AC_phys (physics-model expected, from physics_model.compute())
          - IRRADIATION
        Can include ML model predictions (P_pred_xgb, P_pred_lstm, etc.)
        in which case P_expected is the ensemble average.
    pred_cols : list[str] or None
        Columns with ML model predictions to blend into P_expected.
        If None, only P_AC_phys is used as P_expected.
    blend_weights : list[float] or None
        Weights for blending physics + ML predictions.
        len(blend_weights) must equal 1 + len(pred_cols).
    irr_trip_thresh : float
    irr_soiling_min : float
    soiling_res_factor : float
    shading_spike_sigma : float
    deg_window_days : int
    deg_slope_thresh : float
    """

    def __init__(
        self,
        df: pd.DataFrame,
        pred_cols: list[str] | None = None,
        blend_weights: list[float] | None = None,
        irr_trip_thresh:    float = DEFAULT_IRRADIATION_TRIP_THRESHOLD,
        irr_soiling_min:    float = DEFAULT_IRRADIATION_SOILING_MIN,
        soiling_res_factor: float = DEFAULT_SOILING_RESIDUAL_FACTOR,
        shading_spike_sigma: float = DEFAULT_SHADING_SPIKE_SIGMA,
        deg_window_days:    int   = DEFAULT_DEGRADATION_WINDOW_DAYS,
        deg_slope_thresh:   float = DEFAULT_DEGRADATION_SLOPE_THRESHOLD,
    ):
        self.df = df.copy()
        self.df["DATE_TIME"] = pd.to_datetime(self.df["DATE_TIME"])

        self.pred_cols          = pred_cols or []
        self.blend_weights      = blend_weights
        self.irr_trip_thresh    = irr_trip_thresh
        self.irr_soiling_min    = irr_soiling_min
        self.soiling_res_factor = soiling_res_factor
        self.shading_spike_sigma = shading_spike_sigma
        self.deg_window_days    = deg_window_days
        self.deg_slope_thresh   = deg_slope_thresh

    # -----------------------------------------------------------------------
    # 1. Compute P_expected (blended physics + ML)
    # -----------------------------------------------------------------------

    def _compute_p_expected(self) -> pd.Series:
        """
        Blend physics model and optional ML predictions into P_expected.
        Falls back to pure P_AC_phys if no ML predictions given.
        """
        if "P_AC_phys" not in self.df.columns:
            raise ValueError("DataFrame must contain P_AC_phys. Run physics_model.compute() first.")

        components = [self.df["P_AC_phys"]] + [self.df[c] for c in self.pred_cols if c in self.df.columns]

        if len(components) == 1:
            return components[0].copy()

        if self.blend_weights and len(self.blend_weights) == len(components):
            total_w = sum(self.blend_weights)
            p_exp = sum(w * c for w, c in zip(self.blend_weights, components)) / total_w
        else:
            p_exp = sum(components) / len(components)

        return p_exp

    # -----------------------------------------------------------------------
    # 2. Residual computation
    # -----------------------------------------------------------------------

    def compute_residuals(self) -> pd.DataFrame:
        """
        Compute residual R(t) = P_expected(t) - AC_POWER(t) for each row.
        Also adds σ-bounds and rolling stats per inverter.

        Returns
        -------
        pd.DataFrame with new columns:
            P_expected, R, R_abs, R_pct, R_sigma
        """
        self.df["P_expected"] = self._compute_p_expected()
        self.df["R"]          = self.df["P_expected"] - self.df["AC_POWER"]
        self.df["R_abs"]      = self.df["R"].abs()

        # Global σ for bounds
        R_std = self.df["R"].std()
        self.df["R_sigma"] = self.df["R"] / (R_std + 1e-6)

        # Percentage residual (avoid div/0)
        mask = self.df["P_expected"] > 0
        self.df["R_pct"] = np.nan
        self.df.loc[mask, "R_pct"] = (
            self.df.loc[mask, "R"] / self.df.loc[mask, "P_expected"] * 100
        )

        # Per-inverter rolling statistics (7-day window = 672 steps at 15 min)
        steps_per_day = 96
        window = self.deg_window_days * steps_per_day
        self.df = self.df.sort_values(["SOURCE_KEY", "DATE_TIME"]).reset_index(drop=True)
        grp = self.df.groupby("SOURCE_KEY", group_keys=False)
        self.df["R_roll_mean"] = grp["R"].transform(lambda x: x.rolling(window, min_periods=1).mean())
        self.df["R_roll_std"]  = grp["R"].transform(lambda x: x.rolling(window, min_periods=1).std())

        return self.df

    # -----------------------------------------------------------------------
    # 3. Fault classification (rule-based)
    # -----------------------------------------------------------------------

    def classify_faults(self) -> pd.DataFrame:
        """
        Apply rule-based fault classifier on pre-computed residuals.
        Adds a 'fault_label' column with string fault category.

        Fault priority order (highest to lowest):
            inverter_failure > soiling > shading > degradation > normal

        Returns
        -------
        pd.DataFrame with 'fault_label' and per-fault boolean flag columns.
        """
        if "R" not in self.df.columns:
            self.compute_residuals()

        df = self.df

        R     = df["R"].values
        G     = df["IRRADIATION"].values
        P_act = df["AC_POWER"].values
        R_sig = df["R_sigma"].values

        # Global stats for σ-threshold
        R_std = float(df["R"].std())
        R_mu  = float(df["R"].mean())

        # Soiling δ: fraction of median expected power during high-irradiance hours
        med_p_exp = float(df.loc[df["IRRADIATION"] >= self.irr_soiling_min, "P_expected"].median())
        delta_soiling = self.soiling_res_factor * med_p_exp

        # --- Boolean flags ---
        # 1. Inverter failure: P_actual ≈ 0 while G > trip threshold
        flag_inv_fail = (P_act < INVERTER_FAILURE_POWER_THRESHOLD) & (G > self.irr_trip_thresh)

        # 2. Soiling: R > δ_soiling during high irradiance (positive residual = actual < expected)
        flag_soiling = (R > delta_soiling) & (G >= self.irr_soiling_min) & ~flag_inv_fail

        # 3. Partial shading: sudden transient spike (|R_sigma| > threshold)
        flag_shading = (np.abs(R_sig) > self.shading_spike_sigma) & ~flag_inv_fail & ~flag_soiling

        # 4. Degradation: rolling weekly mean residual exhibits upward monotonic trend
        #    — flag rows where rolling_mean_R > 3σ above overall R_mu
        deg_threshold = R_mu + 3 * R_std
        flag_degrad = (df["R_roll_mean"].values > deg_threshold) & ~flag_inv_fail & ~flag_soiling & ~flag_shading

        # 5. Normal: |R| ≤ 3σ
        flag_normal = ~flag_inv_fail & ~flag_soiling & ~flag_shading & ~flag_degrad

        # Assign labels (priority order)
        labels = np.full(len(df), "normal", dtype=object)
        labels[flag_degrad]   = "degradation"
        labels[flag_shading]  = "shading"
        labels[flag_soiling]  = "soiling"
        labels[flag_inv_fail] = "inverter_failure"

        df["fault_label"]         = labels
        df["flag_inv_fail"]       = flag_inv_fail
        df["flag_soiling"]        = flag_soiling
        df["flag_shading"]        = flag_shading
        df["flag_degradation"]    = flag_degrad
        df["flag_normal"]         = flag_normal

        self.df = df
        return self.df

    # -----------------------------------------------------------------------
    # 4. Full diagnostics pipeline
    # -----------------------------------------------------------------------

    def run_diagnostics(self) -> pd.DataFrame:
        """Run residual computation + fault classification in sequence."""
        print("[DigitalTwin] Computing residuals...")
        self.compute_residuals()
        print("[DigitalTwin] Classifying faults...")
        self.classify_faults()
        return self.df

    # -----------------------------------------------------------------------
    # 5. Summary report
    # -----------------------------------------------------------------------

    def summary_report(self, plant_id: int = 1, save: bool = True) -> pd.DataFrame:
        """
        Print and optionally save a per-inverter fault summary table.

        Returns
        -------
        pd.DataFrame with columns:
            inverter, total_rows, pct_normal, pct_soiling, pct_shading,
            pct_inv_fail, pct_degradation, mean_R, max_R
        """
        if "fault_label" not in self.df.columns:
            self.run_diagnostics()

        df = self.df
        rows = []
        for key, grp in df.groupby("SOURCE_KEY"):
            total = len(grp)
            vc    = grp["fault_label"].value_counts(normalize=True) * 100
            rows.append({
                "inverter":         key,
                "total_rows":       total,
                "pct_normal":       vc.get("normal",           0.0),
                "pct_soiling":      vc.get("soiling",          0.0),
                "pct_shading":      vc.get("shading",          0.0),
                "pct_inv_fail":     vc.get("inverter_failure", 0.0),
                "pct_degradation":  vc.get("degradation",      0.0),
                "mean_R":           grp["R"].mean(),
                "max_R":            grp["R"].max(),
            })

        summary = pd.DataFrame(rows).sort_values("pct_normal", ascending=True)
        print("\n=== Digital Twin Fault Summary Report ===")
        print(summary.to_string(index=False))

        if save:
            path = TABLES_DIR / f"plant{plant_id}_fault_summary.csv"
            summary.to_csv(path, index=False)
            print(f"[DigitalTwin] Table saved -> {path}")

        return summary

    # -----------------------------------------------------------------------
    # 6. Visualisation
    # -----------------------------------------------------------------------

    def plot_residuals(self, inverter_key: str = None, plant_id: int = 1, save: bool = True):
        """
        Time-series plot of residual R(t) with fault flags overlaid for one inverter.
        If inverter_key is None, plots for the inverter with the highest fault rate.
        """
        if "fault_label" not in self.df.columns:
            self.run_diagnostics()

        df = self.df
        if inverter_key is None:
            # Pick inverter with highest non-normal fraction
            vc = df[df["fault_label"] != "normal"].groupby("SOURCE_KEY").size()
            inverter_key = vc.idxmax() if not vc.empty else df["SOURCE_KEY"].iloc[0]

        inv_df = df[df["SOURCE_KEY"] == inverter_key].copy()
        inv_df = inv_df.sort_values("DATE_TIME")

        fault_colors = {
            "normal":           "#27AE60",
            "soiling":          "#F39C12",
            "shading":          "#2980B9",
            "inverter_failure": "#C0392B",
            "degradation":      "#8E44AD",
        }

        fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
        fig.suptitle(f"Digital Twin Residual Analysis — Plant {plant_id}\nInverter: {inverter_key}",
                     fontsize=13, fontweight="bold")

        # Panel 1: Actual vs Expected power
        ax = axes[0]
        ax.plot(inv_df["DATE_TIME"], inv_df["AC_POWER"],   label="Actual AC Power",   color="#2C3E50", lw=0.8, alpha=0.9)
        ax.plot(inv_df["DATE_TIME"], inv_df["P_expected"], label="Expected (Physics)", color="#E74C3C", lw=1.0, alpha=0.8, linestyle="--")
        ax.set_ylabel("Power (kW)")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(alpha=0.3)

        # Panel 2: Residual R(t) with 3σ bounds
        ax = axes[1]
        ax.axhline(0, color="black", lw=0.8, linestyle="-")
        ax.fill_between(inv_df["DATE_TIME"],
                         -3 * inv_df["R"].std(), 3 * inv_df["R"].std(),
                         alpha=0.08, color="steelblue", label="±3σ band")
        for fault, color in fault_colors.items():
            mask = inv_df["fault_label"] == fault
            if mask.sum() > 0:
                ax.scatter(inv_df.loc[mask, "DATE_TIME"], inv_df.loc[mask, "R"],
                           c=color, s=4, label=fault.replace("_", " ").title(), zorder=3, alpha=0.7)
        ax.set_ylabel("Residual R(t)")
        ax.legend(loc="upper right", fontsize=7, ncol=3)
        ax.grid(alpha=0.3)

        # Panel 3: Irradiation
        ax = axes[2]
        ax.plot(inv_df["DATE_TIME"], inv_df["IRRADIATION"], color="#E67E22", lw=0.8, label="Irradiation (W/m²)")
        ax.axhline(self.irr_trip_thresh, color="red",  lw=0.6, linestyle=":", label=f"Trip thresh {self.irr_trip_thresh} W/m²")
        ax.axhline(self.irr_soiling_min, color="orange", lw=0.6, linestyle="--", label=f"Soiling thresh {self.irr_soiling_min} W/m²")
        ax.set_ylabel("Irradiation (W/m²)")
        ax.set_xlabel("Date")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d-%b"))
        ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
        plt.xticks(rotation=25)

        plt.tight_layout()
        if save:
            path = FIGURES_DIR / f"plant{plant_id}_residuals_{inverter_key[:8]}.png"
            plt.savefig(path, dpi=150, bbox_inches="tight")
            print(f"[DigitalTwin] Figure saved -> {path}")
        plt.show()

    def plot_fault_distribution(self, plant_id: int = 1, save: bool = True):
        """Bar chart showing fault label distribution across all inverters."""
        if "fault_label" not in self.df.columns:
            self.run_diagnostics()

        df = self.df
        vc = df["fault_label"].value_counts()

        fig, ax = plt.subplots(figsize=(8, 5))
        colors = ["#27AE60", "#F39C12", "#2980B9", "#C0392B", "#8E44AD"]
        vc.plot(kind="bar", ax=ax, color=colors[:len(vc)], edgecolor="white")
        ax.set_title(f"Plant {plant_id} — Fault Label Distribution", fontsize=13, fontweight="bold")
        ax.set_xlabel("Fault Type")
        ax.set_ylabel("Count")
        ax.bar_label(ax.containers[0], fmt="%d")
        plt.xticks(rotation=20)
        plt.tight_layout()
        if save:
            path = FIGURES_DIR / f"plant{plant_id}_fault_distribution.png"
            plt.savefig(path, dpi=150, bbox_inches="tight")
            print(f"[DigitalTwin] Figure saved -> {path}")
        plt.show()

    # -----------------------------------------------------------------------
    # 7. Residual-based Health Index (HI)
    # -----------------------------------------------------------------------

    def compute_health_index(self, plant_id: int = 1, save: bool = True) -> pd.DataFrame:
        """
        Compute Residual-based Health Index (0% - 100%) for each inverter.

        Returns
        -------
        pd.DataFrame containing per-inverter Health Index metrics & health status grades.
        """
        if "fault_label" not in self.df.columns:
            self.run_diagnostics()

        df = self.df
        rows = []
        for key, grp in df.groupby("SOURCE_KEY"):
            total = len(grp)
            vc = grp["fault_label"].value_counts(normalize=True) * 100
            pct_fail = vc.get("inverter_failure", 0.0)
            pct_soiling = vc.get("soiling", 0.0)
            pct_shading = vc.get("shading", 0.0)
            pct_deg = vc.get("degradation", 0.0)
            pct_non_normal = 100.0 - vc.get("normal", 0.0)

            # Rated expected power benchmark
            p_ref = max(grp["P_expected"].quantile(0.9), 1000.0)
            mean_r = max(0.0, float(grp["R"].mean()))

            # Health Index formulation (0 - 100)
            hi_score = 100.0 - (2.5 * pct_fail + 1.2 * pct_soiling + 0.8 * pct_shading + 1.0 * pct_deg + (mean_r / p_ref) * 20.0)
            hi_score = max(0.0, min(100.0, hi_score))

            if hi_score >= 90.0:
                status = "Optimal / Healthy"
            elif hi_score >= 75.0:
                status = "Mild Derating"
            elif hi_score >= 60.0:
                status = "Moderate Health Sag"
            elif hi_score >= 40.0:
                status = "Severe Health Sag"
            else:
                status = "Critical Failure"

            rows.append({
                "inverter": key,
                "health_index": round(hi_score, 2),
                "health_status": status,
                "pct_non_normal": round(pct_non_normal, 2),
                "pct_inv_fail": round(pct_fail, 2),
                "pct_soiling": round(pct_soiling, 2),
                "pct_shading": round(pct_shading, 2),
                "pct_degradation": round(pct_deg, 2),
            })

        hi_df = pd.DataFrame(rows).sort_values("health_index", ascending=True)
        print("\n=== Inverter Health Index (HI) Report ===")
        print(hi_df.to_string(index=False))

        if save:
            path = TABLES_DIR / f"plant{plant_id}_health_index.csv"
            hi_df.to_csv(path, index=False)
            print(f"[DigitalTwin] Table saved -> {path}")

        return hi_df

    # -----------------------------------------------------------------------
    # 8. Remaining Useful Life (RUL) Estimation
    # -----------------------------------------------------------------------

    def estimate_rul(self, plant_id: int = 1, save: bool = True) -> pd.DataFrame:
        """
        Estimate Remaining Useful Life (RUL in days) based on health degradation trends.

        Returns
        -------
        pd.DataFrame containing inverter HI, degradation slope (%/day), and estimated RUL.
        """
        hi_df = self.compute_health_index(plant_id=plant_id, save=False)
        df = self.df.sort_values(["SOURCE_KEY", "DATE_TIME"])

        rul_rows = []
        for _, row in hi_df.iterrows():
            inv = row["inverter"]
            hi  = row["health_index"]
            grp = df[df["SOURCE_KEY"] == inv]

            # Compute daily health trend using 7-day rolling window
            first_days = grp.head(100)["R"].mean()
            last_days  = grp.tail(100)["R"].mean()
            p_ref = max(grp["P_expected"].quantile(0.9), 1000.0)

            # Daily residual increase rate (kW / day)
            total_days = max((grp["DATE_TIME"].max() - grp["DATE_TIME"].min()).total_seconds() / 86400.0, 1.0)
            residual_drift_rate = (last_days - first_days) / total_days  # kW/day
            deg_slope_per_day = (residual_drift_rate / p_ref) * 100.0    # % health loss per day

            # RUL calculation to threshold HI = 50%
            if hi <= 50.0:
                rul_days = 0.0
                rul_str = "0 days (Immediate Action Needed)"
            elif deg_slope_per_day > 0.05:
                rul_days = (hi - 50.0) / deg_slope_per_day
                rul_str = f"{round(rul_days, 1)} days"
            else:
                rul_days = 365.0
                rul_str = ">365 days (Stable)"

            rul_rows.append({
                "inverter": inv,
                "health_index": hi,
                "deg_slope_pct_per_day": round(deg_slope_per_day, 3),
                "rul_days_numeric": round(rul_days, 1) if isinstance(rul_days, float) else 365.0,
                "estimated_rul": rul_str
            })

        rul_df = pd.DataFrame(rul_rows).sort_values("rul_days_numeric", ascending=True)
        print("\n=== Remaining Useful Life (RUL) Report ===")
        print(rul_df.to_string(index=False))

        if save:
            path = TABLES_DIR / f"plant{plant_id}_rul_estimation.csv"
            rul_df.to_csv(path, index=False)
            print(f"[DigitalTwin] Table saved -> {path}")

        return rul_df

    # -----------------------------------------------------------------------
    # 9. Maintenance Recommendation Engine
    # -----------------------------------------------------------------------

    def generate_maintenance_recommendations(self, plant_id: int = 1, save: bool = True) -> pd.DataFrame:
        """
        Generate prioritized maintenance work orders based on Health Index, RUL, and Faults.

        Returns
        -------
        pd.DataFrame containing maintenance tickets with priority levels and targeted actions.
        """
        rul_df = self.estimate_rul(plant_id=plant_id, save=False)
        hi_df  = self.compute_health_index(plant_id=plant_id, save=False)
        merged = pd.merge(hi_df, rul_df[["inverter", "deg_slope_pct_per_day", "estimated_rul", "rul_days_numeric"]], on="inverter")

        recs = []
        for _, r in merged.iterrows():
            inv = r["inverter"]
            hi = r["health_index"]
            pct_fail = r["pct_inv_fail"]
            pct_soiling = r["pct_soiling"]
            pct_shading = r["pct_shading"]
            rul_num = r["rul_days_numeric"]

            if pct_fail > 0.0 or hi < 40.0:
                priority = "P1 - Critical"
                action = "Immediate Electrical Repair: Inspect DC/AC breakers, fuses, & power module"
                target_subsystem = "Central Inverter Circuit"
            elif pct_soiling > 0.5 or (hi < 75.0 and pct_soiling >= pct_shading):
                priority = "P2 - High"
                action = "Panel Washing: Deploy automated panel cleaning crew for dust removal"
                target_subsystem = "PV Array Glass Surface"
            elif pct_shading > 1.0:
                priority = "P3 - Medium"
                action = "Obstruction Audit: Inspect vegetation growth & row tilt alignment"
                target_subsystem = "Solar Array Field Geometry"
            elif rul_num < 30.0:
                priority = "P4 - Low"
                action = "Thermal Imaging & IV Tracing: Schedule preventive thermography scan"
                target_subsystem = "Photovoltaic Strings"
            else:
                priority = "P5 - Info"
                action = "Routine Continuous Monitoring: No immediate physical intervention required"
                target_subsystem = "SCADA Telemetry"

            recs.append({
                "inverter": inv,
                "health_index": hi,
                "priority_level": priority,
                "recommended_action": action,
                "target_subsystem": target_subsystem,
                "estimated_rul": r["estimated_rul"]
            })

        rec_df = pd.DataFrame(recs).sort_values(["priority_level", "health_index"], ascending=[True, True])
        print("\n=== Prescriptive Maintenance Recommendation Report ===")
        print(rec_df.to_string(index=False))

        if save:
            path = TABLES_DIR / f"plant{plant_id}_maintenance_recommendations.csv"
            rec_df.to_csv(path, index=False)
            print(f"[DigitalTwin] Table saved -> {path}")

        return rec_df


if __name__ == "__main__":
    from src.preprocessing import load_and_merge
    from src.physics_model import compute_physics_reference

    for pid in [1, 2]:
        df = load_and_merge(pid)
        df = compute_physics_reference(df, plant_id=pid)
        dt = DigitalTwin(df)
        df_flagged = dt.run_diagnostics()
        summary = dt.summary_report(plant_id=pid)
        dt.compute_health_index(plant_id=pid)
        dt.estimate_rul(plant_id=pid)
        dt.generate_maintenance_recommendations(plant_id=pid)
        dt.plot_fault_distribution(plant_id=pid)
        dt.plot_residuals(plant_id=pid)


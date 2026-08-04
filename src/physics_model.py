"""
physics_model.py
================
First-principles PV physics model implementing:
  1. NOCT-based module temperature estimation
  2. Temperature-corrected DC power (STC parameters)
  3. AC power conversion using measured or assumed inverter efficiency
  4. Residual P_expected computation for the Digital Twin engine

Reference equations from IEC 61215 / IEEE 1513 and standard PV textbooks.

Usage
-----
    from src.physics_model import PhysicsModel
    phys = PhysicsModel(P_stc=250, NOCT=45, gamma=-0.004, eta_inv=0.96)
    df = phys.compute(df)   # adds P_module_temp, P_DC_phys, P_AC_phys columns
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Default PV / inverter constants (can be overridden per plant)
# ---------------------------------------------------------------------------
DEFAULT_P_STC     = 250.0   # W — rated peak power per module at STC
DEFAULT_G_STC     = 1000.0  # W/m² — irradiance at Standard Test Conditions
DEFAULT_T_STC     = 25.0    # °C   — cell temperature at STC
DEFAULT_NOCT      = 45.0    # °C   — Nominal Operating Cell Temperature
DEFAULT_GAMMA     = -0.004  # /°C  — power temperature coefficient (silicon PV)
DEFAULT_ETA_INV   = 0.96    # —    — nominal inverter efficiency (fallback)
SOILING_FACTOR    = 1.0     # —    — 1.0 = no soiling; < 1.0 = degraded


class PhysicsModel:
    """
    Single-diode / NOCT physics model for a PV system.

    Parameters
    ----------
    P_stc : float
        Rated peak power of one PV module at STC [W].
        For plant-level predictions, this is the aggregate installed capacity [kW].
    G_stc : float
        Reference irradiance at STC [W/m²]. Default 1000.
    T_stc : float
        Reference cell temperature at STC [°C]. Default 25.
    NOCT : float
        Nominal Operating Cell Temperature [°C]. Default 45.
    gamma : float
        Power temperature coefficient [1/°C]. Typically -0.004 for c-Si.
    eta_inv : float
        Fallback inverter efficiency (used when measured efficiency unavailable).
    soiling_factor : float
        Optical soiling/dust factor in [0, 1]. 1.0 = clean.
    """

    def __init__(
        self,
        P_stc: float = DEFAULT_P_STC,
        G_stc: float = DEFAULT_G_STC,
        T_stc: float = DEFAULT_T_STC,
        NOCT: float = DEFAULT_NOCT,
        gamma: float = DEFAULT_GAMMA,
        eta_inv: float = DEFAULT_ETA_INV,
        soiling_factor: float = SOILING_FACTOR,
    ):
        self.P_stc         = P_stc
        self.G_stc         = G_stc
        self.T_stc         = T_stc
        self.NOCT          = NOCT
        self.gamma         = gamma
        self.eta_inv       = eta_inv
        self.soiling_factor = soiling_factor

    # ------------------------------------------------------------------
    # 1. Module temperature (NOCT formula)
    # ------------------------------------------------------------------

    def module_temperature(self, T_ambient: np.ndarray, G: np.ndarray) -> np.ndarray:
        """
        Estimate PV module cell temperature using the NOCT thermal balance.

        Formula
        -------
        T_module = T_ambient + G * (NOCT - 20) / 800

        Parameters
        ----------
        T_ambient : array-like [°C]
        G         : array-like [W/m²]

        Returns
        -------
        T_module  : np.ndarray [°C]
        """
        T_ambient = np.asarray(T_ambient, dtype=float)
        G         = np.asarray(G,         dtype=float)
        T_module  = T_ambient + G * ((self.NOCT - 20.0) / 800.0)
        return T_module

    # ------------------------------------------------------------------
    # 2. Temperature-corrected DC power
    # ------------------------------------------------------------------

    def dc_power(self, G: np.ndarray, T_module: np.ndarray) -> np.ndarray:
        """
        Compute theoretical DC power using the STC-normalized equation.

        Formula
        -------
        P_DC = P_stc * (G / G_stc) * [1 + gamma * (T_module - T_stc)] * soiling_factor

        Parameters
        ----------
        G        : array-like [W/m²] incident irradiance
        T_module : array-like [°C]  module cell temperature

        Returns
        -------
        P_DC_phys : np.ndarray  [same units as P_stc]
        """
        G        = np.asarray(G,        dtype=float)
        T_module = np.asarray(T_module, dtype=float)
        irr_ratio    = G / self.G_stc
        temp_factor  = 1.0 + self.gamma * (T_module - self.T_stc)
        P_DC         = self.P_stc * irr_ratio * temp_factor * self.soiling_factor
        # Physical constraint: power cannot be negative
        P_DC = np.clip(P_DC, 0.0, None)
        return P_DC

    # ------------------------------------------------------------------
    # 3. AC power conversion
    # ------------------------------------------------------------------

    def ac_power(self, P_DC: np.ndarray, eta_inv: np.ndarray | float = None) -> np.ndarray:
        """
        Convert theoretical DC power to AC using inverter efficiency.

        Parameters
        ----------
        P_DC    : array-like  theoretical DC power
        eta_inv : array-like or float, optional
            Measured inverter efficiency per row. Falls back to self.eta_inv if None.

        Returns
        -------
        P_AC_phys : np.ndarray
        """
        P_DC = np.asarray(P_DC, dtype=float)
        if eta_inv is None:
            eta = self.eta_inv
        else:
            eta = np.asarray(eta_inv, dtype=float)
            # Fill NaN efficiencies with default
            eta = np.where(np.isnan(eta), self.eta_inv, eta)
            eta = np.clip(eta, 0.0, 1.0)
        return P_DC * eta

    # ------------------------------------------------------------------
    # 4. Full pipeline on a DataFrame
    # ------------------------------------------------------------------

    def compute(self, df: pd.DataFrame, use_measured_temp: bool = True) -> pd.DataFrame:
        """
        Annotate a merged dataframe with physics-model columns.

        Adds columns
        ------------
        P_module_temp_phys   : NOCT-estimated module temperature [°C]
        P_DC_phys            : Theoretical DC power
        P_AC_phys            : Theoretical AC power (= P_expected for Digital Twin)

        Parameters
        ----------
        df : pd.DataFrame
            Must contain: IRRADIATION, AMBIENT_TEMPERATURE.
            Optionally: MODULE_TEMPERATURE (used when use_measured_temp=True),
                        inv_efficiency (measured inverter efficiency).
        use_measured_temp : bool
            If True and MODULE_TEMPERATURE exists, use measured Tm instead of NOCT estimate.
            Set to False to always use NOCT formula (useful for calibration).

        Returns
        -------
        pd.DataFrame with new columns appended.
        """
        df = df.copy()

        G         = df["IRRADIATION"].values
        T_ambient = df["AMBIENT_TEMPERATURE"].values

        # --- Module temperature ---
        T_module_noct = self.module_temperature(T_ambient, G)
        df["P_module_temp_phys"] = T_module_noct

        if use_measured_temp and "MODULE_TEMPERATURE" in df.columns:
            T_module = df["MODULE_TEMPERATURE"].values
            # Fill NaN (missing sensor readings) with NOCT estimate
            T_module = np.where(np.isnan(T_module), T_module_noct, T_module)
        else:
            T_module = T_module_noct

        # --- DC power ---
        P_DC_phys = self.dc_power(G, T_module)
        df["P_DC_phys"] = P_DC_phys

        # --- AC power ---
        eta = df["inv_efficiency"].values if "inv_efficiency" in df.columns else None
        P_AC_phys = self.ac_power(P_DC_phys, eta)
        df["P_AC_phys"] = P_AC_phys

        return df

    # ------------------------------------------------------------------
    # 5. Calibration helpers
    # ------------------------------------------------------------------

    def calibrate_P_stc(self, df: pd.DataFrame) -> float:
        """
        Empirically calibrate P_stc by scaling until mean(P_DC_phys) ≈ mean(DC_POWER).
        Updates self.P_stc in-place and returns the calibrated value.

        Parameters
        ----------
        df : pd.DataFrame with DC_POWER, IRRADIATION, MODULE_TEMPERATURE.

        Returns
        -------
        float — calibrated P_stc
        """
        G         = df["IRRADIATION"].values
        T_module  = df["MODULE_TEMPERATURE"].values if "MODULE_TEMPERATURE" in df.columns else None
        T_ambient = df["AMBIENT_TEMPERATURE"].values

        if T_module is None:
            T_module = self.module_temperature(T_ambient, G)

        # Compute unit-P_stc power (P_stc=1)
        self.P_stc = 1.0
        P_unit = self.dc_power(G, T_module)

        actual_mean = df["DC_POWER"].mean()
        phys_unit_mean = P_unit.mean()

        if phys_unit_mean > 0:
            self.P_stc = actual_mean / phys_unit_mean
        else:
            self.P_stc = DEFAULT_P_STC

        print(f"[PhysicsModel] Calibrated P_stc = {self.P_stc:.4f}")
        return self.P_stc


def compute_physics_reference(df: pd.DataFrame, plant_id: int = 1) -> pd.DataFrame:
    """
    Convenience function: instantiate PhysicsModel, calibrate P_stc,
    and annotate the dataframe in one call.

    Parameters
    ----------
    df       : pd.DataFrame from preprocessing.load_and_merge()
    plant_id : int  (for display only)

    Returns
    -------
    pd.DataFrame with P_DC_phys, P_AC_phys, P_module_temp_phys columns.
    """
    model = PhysicsModel()
    print(f"[PhysicsModel] Calibrating Plant {plant_id}...")
    model.calibrate_P_stc(df)
    df_out = model.compute(df)
    print(f"[PhysicsModel] P_AC_phys mean = {df_out['P_AC_phys'].mean():.2f}  "
          f"| AC_POWER mean = {df_out['AC_POWER'].mean():.2f}")
    return df_out


if __name__ == "__main__":
    from src.preprocessing import load_and_merge
    for pid in [1, 2]:
        df = load_and_merge(pid)
        df = compute_physics_reference(df, plant_id=pid)
        print(df[["DATE_TIME", "AC_POWER", "P_AC_phys"]].head(5))
        print()

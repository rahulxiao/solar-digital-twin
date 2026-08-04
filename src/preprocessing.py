"""
preprocessing.py
================
Data ingestion, timestamp harmonization, 15-min resampling,
weather-inverter merging, and feature engineering for both solar plants.

Usage
-----
    from src.preprocessing import load_and_merge
    df_plant1 = load_and_merge(plant_id=1, data_dir="data")
    df_plant2 = load_and_merge(plant_id=2, data_dir="data")
"""

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DATA_DIR = Path(__file__).resolve().parent.parent  # project root (same dir as CSVs)

GENERATION_FILES = {
    1: "Plant_1_Generation_Data.csv",
    2: "Plant_2_Generation_Data.csv",
}
WEATHER_FILES = {
    1: "Plant_1_Weather_Sensor_Data.csv",
    2: "Plant_2_Weather_Sensor_Data.csv",
}

LAG_WINDOWS = {
    "15min": 1,   # 1 step  = 15 minutes
    "1hr":   4,   # 4 steps = 1 hour
    "24hr": 96,   # 96 steps = 24 hours
}


# ---------------------------------------------------------------------------
# 1. Loading helpers
# ---------------------------------------------------------------------------

def _parse_generation_timestamp(series: pd.Series) -> pd.Series:
    """
    Parse generation CSV timestamps — supports both formats found in the dataset:
      - Plant 1: DD-MM-YYYY HH:MM  (e.g. '15-05-2020 00:00')
      - Plant 2: YYYY-MM-DD HH:MM:SS (same as weather sensor format)
    """
    # Try Plant 1 format first
    parsed = pd.to_datetime(series, format="%d-%m-%Y %H:%M", dayfirst=True, errors="coerce")
    # For rows that failed (NaT), try the ISO format used by Plant 2
    mask_nat = parsed.isna()
    if mask_nat.any():
        parsed_iso = pd.to_datetime(series[mask_nat], format="%Y-%m-%d %H:%M:%S", errors="coerce")
        parsed = parsed.copy()
        parsed[mask_nat] = parsed_iso
    return parsed


def _parse_weather_timestamp(series: pd.Series) -> pd.Series:
    """Parse YYYY-MM-DD HH:MM:SS format used in weather CSVs."""
    return pd.to_datetime(series, format="%Y-%m-%d %H:%M:%S", errors="coerce")


def load_generation(plant_id: int, data_dir: str | Path = None) -> pd.DataFrame:
    """
    Load and parse generation CSV for a given plant.

    Parameters
    ----------
    plant_id : int
        1 or 2.
    data_dir : str or Path, optional
        Directory containing the CSV files. Defaults to project root.

    Returns
    -------
    pd.DataFrame with parsed DATE_TIME index.
    """
    base = Path(data_dir) if data_dir else DATA_DIR
    filepath = base / GENERATION_FILES[plant_id]
    df = pd.read_csv(filepath)
    df["DATE_TIME"] = _parse_generation_timestamp(df["DATE_TIME"])
    df = df.dropna(subset=["DATE_TIME"])
    df = df.sort_values("DATE_TIME").reset_index(drop=True)
    df["PLANT_ID"] = plant_id  # ensure consistency
    return df


def load_weather(plant_id: int, data_dir: str | Path = None) -> pd.DataFrame:
    """
    Load and parse weather sensor CSV for a given plant.

    Parameters
    ----------
    plant_id : int
        1 or 2.
    data_dir : str or Path, optional
        Directory containing the CSV files. Defaults to project root.

    Returns
    -------
    pd.DataFrame with parsed DATE_TIME index.
    """
    base = Path(data_dir) if data_dir else DATA_DIR
    filepath = base / WEATHER_FILES[plant_id]
    df = pd.read_csv(filepath)
    df["DATE_TIME"] = _parse_weather_timestamp(df["DATE_TIME"])
    df = df.dropna(subset=["DATE_TIME"])
    df = df.sort_values("DATE_TIME").reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# 2. Resampling
# ---------------------------------------------------------------------------

def _resample_weather_15min(weather_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate weather sensor readings to 15-minute mean intervals.
    Weather sensors may have sub-15-min readings or irregular timestamps.
    """
    weather_df = weather_df.set_index("DATE_TIME")
    numeric_cols = weather_df.select_dtypes(include=[np.number]).columns.tolist()
    weather_15 = weather_df[numeric_cols].resample("15min").mean().interpolate("linear")
    weather_15 = weather_15.reset_index()
    return weather_15


# ---------------------------------------------------------------------------
# 3. Merging
# ---------------------------------------------------------------------------

def merge_generation_weather(gen_df: pd.DataFrame, weather_df: pd.DataFrame) -> pd.DataFrame:
    """
    Inner-join weather features onto inverter-level generation data
    on DATE_TIME (15-minute aligned).

    Parameters
    ----------
    gen_df : pd.DataFrame
        Generation dataframe from load_generation().
    weather_df : pd.DataFrame
        Weather dataframe from load_weather().

    Returns
    -------
    pd.DataFrame
        Merged frame with weather columns appended to each inverter row.
    """
    weather_resampled = _resample_weather_15min(weather_df)

    # Round both to 15-minute frequency to align keys
    gen_df["DATE_TIME"] = gen_df["DATE_TIME"].dt.round("15min")
    weather_resampled["DATE_TIME"] = weather_resampled["DATE_TIME"].dt.round("15min")

    # Keep only relevant weather columns
    weather_cols = ["DATE_TIME", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "IRRADIATION"]
    weather_resampled = weather_resampled[[c for c in weather_cols if c in weather_resampled.columns]]

    merged = pd.merge(gen_df, weather_resampled, on="DATE_TIME", how="inner")
    merged = merged.sort_values(["SOURCE_KEY", "DATE_TIME"]).reset_index(drop=True)
    return merged


# ---------------------------------------------------------------------------
# 4. Feature Engineering
# ---------------------------------------------------------------------------

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add temporal, thermal, efficiency, lag, and rolling features.

    New columns added
    -----------------
    hour, day_of_year, month, sin_hour, cos_hour
    delta_T          : MODULE_TEMPERATURE - AMBIENT_TEMPERATURE
    inv_efficiency   : AC_POWER / DC_POWER (NaN where DC_POWER == 0)
    ac_power_lag_15min, ac_power_lag_1hr, ac_power_lag_24hr
    irr_lag_15min, irr_lag_1hr
    ac_power_roll_mean_1hr, ac_power_roll_std_1hr

    Parameters
    ----------
    df : pd.DataFrame
        Merged generation + weather dataframe.

    Returns
    -------
    pd.DataFrame with new feature columns.
    """
    df = df.copy()
    dt = pd.to_datetime(df["DATE_TIME"])

    # --- Temporal features ---
    df["hour"]       = dt.dt.hour + dt.dt.minute / 60.0
    df["day_of_year"] = dt.dt.dayofyear
    df["month"]      = dt.dt.month
    df["sin_hour"]   = np.sin(2 * np.pi * df["hour"] / 24.0)
    df["cos_hour"]   = np.cos(2 * np.pi * df["hour"] / 24.0)
    df["sin_doy"]    = np.sin(2 * np.pi * df["day_of_year"] / 365.0)
    df["cos_doy"]    = np.cos(2 * np.pi * df["day_of_year"] / 365.0)

    # --- Thermal delta ---
    if "MODULE_TEMPERATURE" in df.columns and "AMBIENT_TEMPERATURE" in df.columns:
        df["delta_T"] = df["MODULE_TEMPERATURE"] - df["AMBIENT_TEMPERATURE"]

    # --- Inverter efficiency (AC / DC) ---
    if "AC_POWER" in df.columns and "DC_POWER" in df.columns:
        mask = df["DC_POWER"] > 0
        df["inv_efficiency"] = np.nan
        df.loc[mask, "inv_efficiency"] = df.loc[mask, "AC_POWER"] / df.loc[mask, "DC_POWER"]
        # Clip to physical range [0, 1]
        df["inv_efficiency"] = df["inv_efficiency"].clip(0, 1)

    # --- Lag & rolling features (per inverter SOURCE_KEY) ---
    df = df.sort_values(["SOURCE_KEY", "DATE_TIME"]).reset_index(drop=True)
    groups = df.groupby("SOURCE_KEY", group_keys=False)

    for label, n_steps in LAG_WINDOWS.items():
        df[f"ac_power_lag_{label}"] = groups["AC_POWER"].shift(n_steps)

    df["irr_lag_15min"] = groups["IRRADIATION"].shift(1)
    df["irr_lag_1hr"]   = groups["IRRADIATION"].shift(4)

    df["ac_power_roll_mean_1hr"] = groups["AC_POWER"].transform(
        lambda x: x.rolling(4, min_periods=1).mean()
    )
    df["ac_power_roll_std_1hr"] = groups["AC_POWER"].transform(
        lambda x: x.rolling(4, min_periods=1).std()
    )

    return df


# ---------------------------------------------------------------------------
# 5. Master pipeline
# ---------------------------------------------------------------------------

def load_and_merge(plant_id: int, data_dir: str | Path = None, drop_nighttime: bool = True) -> pd.DataFrame:
    """
    Full preprocessing pipeline for one plant.

    Steps
    -----
    1. Load generation & weather CSVs.
    2. Merge on 15-min aligned DATE_TIME.
    3. Engineer temporal, thermal, lag, and efficiency features.
    4. Optionally drop nighttime rows (IRRADIATION == 0).

    Parameters
    ----------
    plant_id : int
        1 or 2.
    data_dir : str or Path, optional
        Override default data directory.
    drop_nighttime : bool
        If True, removes rows where IRRADIATION == 0 (nighttime).

    Returns
    -------
    pd.DataFrame
        Clean, feature-rich dataframe ready for modelling.
    """
    print(f"[preprocessing] Loading Plant {plant_id} data...")
    gen_df     = load_generation(plant_id, data_dir)
    weather_df = load_weather(plant_id, data_dir)

    print(f"  Generation rows : {len(gen_df):,}")
    print(f"  Weather rows    : {len(weather_df):,}")
    print(f"  Inverters       : {gen_df['SOURCE_KEY'].nunique()}")

    merged = merge_generation_weather(gen_df, weather_df)
    print(f"  Merged rows     : {len(merged):,}")

    df = engineer_features(merged)

    if drop_nighttime and "IRRADIATION" in df.columns:
        before = len(df)
        df = df[df["IRRADIATION"] > 0].reset_index(drop=True)
        print(f"  Dropped {before - len(df):,} nighttime rows -> {len(df):,} daytime rows")

    # Final null report
    null_pct = df.isnull().mean() * 100
    high_null = null_pct[null_pct > 5]
    if not high_null.empty:
        print(f"  [WARNING] Columns with >5% nulls: {high_null.to_dict()}")

    print(f"  Final shape     : {df.shape}")
    return df


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return the list of ML-ready numeric feature columns (excludes ID and target)."""
    exclude = {"DATE_TIME", "PLANT_ID", "SOURCE_KEY", "AC_POWER", "DC_POWER",
               "DAILY_YIELD", "TOTAL_YIELD"}
    return [c for c in df.select_dtypes(include=[np.number]).columns if c not in exclude]


def train_test_split_temporal(df: pd.DataFrame, test_ratio: float = 0.2):
    """
    Chronological 80/20 split — NO random shuffling to preserve time-series integrity.

    Parameters
    ----------
    df : pd.DataFrame
        Full merged dataframe (sorted by DATE_TIME already).
    test_ratio : float
        Fraction reserved for testing (last N rows).

    Returns
    -------
    train_df, test_df : tuple of pd.DataFrame
    """
    n = len(df)
    split_idx = int(n * (1 - test_ratio))
    train_df = df.iloc[:split_idx].copy()
    test_df  = df.iloc[split_idx:].copy()
    print(f"[split] Train: {len(train_df):,} rows | Test: {len(test_df):,} rows")
    return train_df, test_df


if __name__ == "__main__":
    # Quick smoke test
    for pid in [1, 2]:
        df = load_and_merge(pid)
        train, test = train_test_split_temporal(df)
        print(f"Plant {pid} features: {get_feature_columns(df)}\n")

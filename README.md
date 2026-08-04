# Physics-Informed Digital Twin & Explainable AI for Solar Power Generation Forecasting and Fault Diagnostics

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Framework-PyTorch_XGBoost](https://img.shields.io/badge/Framework-PyTorch%20%7C%20XGBoost-orange.svg)](https://pytorch.org/)
[![Domain-Solar_Energy_Digital_Twin](https://img.shields.io/badge/Domain-Solar%20Energy%20%26%20Digital%20Twin-green.svg)](#)
[![Target-Q1_Journal](https://img.shields.io/badge/Target-Q1%20Publication-purple.svg)](#)

---

## 📌 Executive Summary

This repository contains the methodology, theoretical blueprint, code architecture, and analytical workflows for developing a **Physics-Informed Digital Twin (PI-DT)** of a grid-connected photovoltaic (PV) solar power plant. Utilizing the Kaggle **Solar Power Generation Dataset** (comprising generation and weather sensor data from Plant 1 and Plant 2 over a 34-day monitoring period), this project bridges **first-principles physical modeling**, **state-of-the-art machine learning / deep learning**, and **Explainable AI (SHAP)**.

The framework provides:
1. **Accurate Power Forecasting**: Utilizing sequence-to-sequence neural architectures (LSTM, GRU) and gradient boosted trees (XGBoost, LightGBM).
2. **First-Principles Physics Grounding**: Modeling irradiance-to-power efficiency and panel thermal behavior ($T_{\text{module}}$).
3. **Digital Twin Anomaly Detection**: Continuous residual auditing ($\Delta P = P_{\text{expected}} - P_{\text{actual}}$) to detect panel degradation, soiling, shading, and inverter trip faults.
4. **Q1 Journal Interpretability**: Global and local feature attributions via SHAP (SHapley Additive exPlanations).

---

## 📖 The Story of the System: How It Works & What Happens

Imagine a multi-megawatt solar power plant spanning hundreds of acres. Thousands of photovoltaic panels feed into 22 central inverters. Every 15 minutes, weather stations capture solar irradiance, ambient temperature, and panel heat, while inverters log DC power, AC power, and yield.

```
       ┌────────────────────────┐      ┌────────────────────────┐
       │ Weather Sensor Data    │      │ Inverter Generation Data│
       │  - Irradiance (G)      │      │  - DC Power & AC Power │
       │  - Module Temp (Tm)    │      │  - Daily & Total Yield │
       │  - Ambient Temp (Ta)   │      │  - 22 Inverter Keys    │
       └───────────┬────────────┘      └───────────┬────────────┘
                   │                               │
                   ▼                               ▼
       ┌────────────────────────────────────────────────────────┐
       │             Step 1: Data Preprocessing & Alignment      │
       │    - Timestamp standardization & 15-min resample      │
       │    - Merging weather vector onto 22 inverter streams   │
       └───────────────────────────┬────────────────────────────┘
                                   │
                   ┌───────────────┴───────────────┐
                   ▼                               ▼
       ┌───────────────────────┐       ┌───────────────────────┐
       │ Step 2: Physical Twin │       │ Step 3: AI Machine    │
       │  Single-diode thermal │       │  Learning / DL Twin   │
       │  energy balance model │       │ (XGBoost, LSTM, GRU)  │
       └───────────┬───────────┘       └───────────┬───────────┘
                   │                               │
                   └───────────────┬───────────────┘
                                   ▼
       ┌────────────────────────────────────────────────────────┐
       │   Step 4: Physics-Informed Hybrid Digital Twin Engine   │
       │    P_expected(t) vs P_actual(t) Continuous Auditing    │
       └───────────────────────────┬────────────────────────────┘
                                   │
                                   ▼
       ┌────────────────────────────────────────────────────────┐
       │        Step 5: Fault Detection & Anomaly Classifier     │
       │  - Soiling / Dust Accumulation    - Inverter Trip      │
       │  - Partial Shading                - Degradation       │
       └───────────────────────────┬────────────────────────────┘
                                   │
                                   ▼
       ┌────────────────────────────────────────────────────────┐
       │   Step 6: Explainable AI & Q1 Performance Evaluation  │
       │  - Metrics: RMSE, MAE, MAPE, R²                        │
       │  - SHAP summary, dependence & waterfall plots         │
       └────────────────────────────────────────────────────────┘
```

### The Operational Narrative:
1. **The Sunlight Hits the Sensors**: As dawn breaks, irradiance $G(t)$ increases. The physical model uses heat balance dynamics to compute the expected module temperature $T_m$ and theoretical AC power $P_{\text{phys}}(t)$.
2. **The AI Models Predict the Yield**: Concurrently, trained deep learning models (LSTM/GRU) process temporal sequences (irradiance, past yield, temperature, time-of-day features) to output predicted power $P_{\text{AI}}(t)$.
3. **The Digital Twin Audits Plant Health**: The Digital Twin compares actual output $P_{\text{actual}}(t)$ against expected output $P_{\text{expected}}(t)$.
   - **Normal State**: $P_{\text{actual}} \approx P_{\text{expected}}$. Residual is minimal.
   - **Soiling / Dust**: $P_{\text{actual}}$ sags below $P_{\text{expected}}$ during peak irradiance hours ($G > 600 \text{ W/m}^2$).
   - **Inverter Failure**: AC power drops to zero while solar irradiance remains high.
   - **Panel Degradation**: Progressive downward drift in power output over time relative to irradiance.
4. **SHAP Explains the Root Cause**: SHAP attributions highlight whether performance drop is driven by high module heat ($T_m$), low irradiance ($G$), or an abnormal inverter conversion metric.

---

## 📊 Dataset Structure & Data Preprocessing Pipeline

The project utilizes four primary datasets collected across two distinct solar plants (`Plant 1` and `Plant 2`):

| File Name | Record Count | Key Features | Primary Role |
| :--- | :--- | :--- | :--- |
| `Plant_1_Generation_Data.csv` | ~68,780 | `DATE_TIME`, `PLANT_ID`, `SOURCE_KEY` (Inverter ID), `DC_POWER`, `AC_POWER`, `DAILY_YIELD`, `TOTAL_YIELD` | Plant 1 Generation Target |
| `Plant_1_Weather_Sensor_Data.csv` | ~3,184 | `DATE_TIME`, `PLANT_ID`, `SOURCE_KEY` (Sensor ID), `AMBIENT_TEMPERATURE`, `MODULE_TEMPERATURE`, `IRRADIATION` | Plant 1 Environmental Drivers |
| `Plant_2_Generation_Data.csv` | ~67,698 | Same schema as Plant 1 Generation Data | Plant 2 Generation Target |
| `Plant_2_Weather_Sensor_Data.csv` | ~3,259 | Same schema as Plant 1 Weather Sensor Data | Plant 2 Environmental Drivers |

### Data Cleaning & Merging Strategy
- **Timestamp Harmonization**:
  - `Generation_Data.csv` uses format `DD-MM-YYYY HH:MM` (e.g., `15-05-2020 00:00`).
  - `Weather_Sensor_Data.csv` uses format `YYYY-MM-DD HH:MM:SS` (e.g., `2020-05-15 00:00:00`).
  - Both datasets are parsed into standardized `datetime64[ns]` objects and aligned on 15-minute intervals.
- **Multivariate Inverter Merging**:
  - Weather data is collected at plant-level sensor units (`SOURCE_KEY` = `HmiyD2TTLFNqkNe` for Plant 1).
  - Weather features (`IRRADIATION`, `AMBIENT_TEMPERATURE`, `MODULE_TEMPERATURE`) are inner-joined with inverter-level generation data on `DATE_TIME`.
- **Feature Engineering**:
  - **Temporal Features**: Hour of day, Day of year, Sine/Cosine cyclically encoded time components (`sin_hour`, `cos_hour`).
  - **Thermal Delta**: $\Delta T = T_{\text{module}} - T_{\text{ambient}}$.
  - **Inverter Efficiency**: $\eta_{\text{inv}} = \frac{P_{\text{AC}}}{P_{\text{DC}}}$ (filtered for $P_{\text{DC}} > 0$).
  - **Lagged & Rolling Features**: 15-min, 1-hour, and 24-hour lag windows for time-series forecasting.

---

## ☀️ Physics-Based PV Modeling (First Principles)

The physical model computes theoretical power output $P_{\text{phys}}$ as a function of incident solar radiation and panel thermal behavior:

### 1. Panel Temperature Dynamics (NOCT Formula)
$$T_{\text{module}} = T_{\text{ambient}} + G \cdot \left( \frac{\text{NOCT} - 20}{800} \right)$$
where $\text{NOCT}$ (Nominal Operating Cell Temperature) is typically $45^\circ\text{C}$.

### 2. Temperature-Corrected DC Power Equation
$$P_{\text{DC, phys}} = P_{STC} \cdot \left(\frac{G}{G_{STC}}\right) \cdot \left[ 1 + \gamma \cdot (T_{\text{module}} - T_{STC}) \right]$$
- $P_{STC}$: Rated peak power output at Standard Test Conditions ($1000 \text{ W/m}^2$, $25^\circ\text{C}$).
- $G_{STC} = 1000 \text{ W/m}^2$.
- $\gamma \approx -0.004 / ^\circ\text{C}$ (PV temperature coefficient).

### 3. AC Conversion Equation
$$P_{\text{AC, phys}} = P_{\text{DC, phys}} \cdot \eta_{\text{inv}}(P_{\text{DC, phys}})$$

---

## 🤖 Machine Learning & Deep Learning Architectures

We implement and evaluate a hierarchy of data-driven models:

### 1. Classical Tree-Based Models
- **XGBoost (Extreme Gradient Boosting)**: Tuned with max depth, learning rate, subsample ratio, and tree estimators.
- **LightGBM & Random Forest**: Fast gradient boosting for tabular baseline benchmarks.

### 2. Deep Learning Sequence Models
- **LSTM (Long Short-Term Memory)**: Captures non-linear dependencies across time windows ($T-4 \dots T$).
- **GRU (Gated Recurrent Unit)**: Streamlined recurrent neural architecture for fast convergence on temporal sequences.

### 3. Physics-Informed Machine Learning (PIML / PINN Loss)
Custom loss function enforcing energy conservation physical constraints:
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{MSE}}(Y_{\text{pred}}, Y_{\text{actual}}) + \lambda \cdot \max(0, Y_{\text{pred}} - P_{\text{phys, max}})$$
where $\lambda$ penalizes predictions exceeding theoretical physical limits.

---

## 🔄 Digital Twin Engine & Continuous Fault Diagnostics

The Physics-Informed Digital Twin maintains a continuous health audit of every inverter:

```
Residual R(t) = P_expected(t) - P_actual(t)
```

| Fault State | Signature Condition | Physical Mechanism |
| :--- | :--- | :--- |
| **Normal Operation** | $\|R(t)\| \le 3\sigma$ | System running optimal |
| **Soiling / Dust** | $R(t) > \delta_{\text{soiling}}$ during high $G(t)$ | Dust blocks optical irradiance |
| **Partial Shading** | Sudden transient spike in $R(t)$ for specific inverter | Cloud cover or physical obstruction |
| **Inverter Failure** | $P_{\text{actual}} = 0$ while $G(t) > 200 \text{ W/m}^2$ | Grid disconnection / trip |
| **Panel Degradation** | Monotonic upward slope in weekly mean $\bar{R}(t)$ | Aging cells / EVA yellowing |

---

## 📈 Model Evaluation Metrics & SHAP Interpretability

### Performance Metrics
1. **Root Mean Squared Error (RMSE)**:
   $$\text{RMSE} = \sqrt{\frac{1}{N} \sum_{i=1}^{N} (y_i - \hat{y}_i)^2}$$
2. **Mean Absolute Error (MAE)**:
   $$\text{MAE} = \frac{1}{N} \sum_{i=1}^{N} |y_i - \hat{y}_i|$$
3. **Mean Absolute Percentage Error (MAPE)**:
   $$\text{MAPE} = \frac{100\%}{N} \sum_{i=1}^{N} \left| \frac{y_i - \hat{y}_i}{y_i} \right| \quad (y_i \neq 0)$$
4. **Coefficient of Determination ($R^2$)**:
   $$R^2 = 1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$$

### Explainable AI (SHAP Framework)
To meet Q1 publication standards, SHAP analysis explains feature dynamics:
- **Summary Plots**: Ranks global impact of `IRRADIATION`, `MODULE_TEMPERATURE`, `AMBIENT_TEMPERATURE`, and time features.
- **Dependence Plots**: Illustrates non-linear interactions between Module Temperature and Power Output.
- **Waterfall / Force Plots**: Analyzes individual inverter predictions during abnormal operational events.

---

## 📁 Recommended Repository Structure

```
solar-digital-twin/
│
├── README.md                           # Project Master Documentation & Journal Blueprint
├── requirements.txt                     # Python Dependencies (torch, xgboost, shap, etc.)
│
├── data/                               # Dataset Storage
│   ├── Plant_1_Generation_Data.csv
│   ├── Plant_1_Weather_Sensor_Data.csv
│   ├── Plant_2_Generation_Data.csv
│   └── Plant_2_Weather_Sensor_Data.csv
│
├── src/                                # Core Source Code Package
│   ├── __init__.py
│   ├── preprocessing.py                # Timestamp parsing, resample, merging, lagging
│   ├── physics_model.py                # Thermal & Photovoltaic mathematical equations
│   ├── ml_models.py                    # XGBoost, LightGBM, Random Forest trainers
│   ├── dl_models.py                    # PyTorch LSTM & GRU architectures
│   ├── digital_twin.py                 # Residual analysis & fault diagnosis engine
│   └── explainability.py               # SHAP interpreter & visualizer
│
├── notebooks/                          # Interactive Research Notebooks
│   ├── 01_EDA_and_Preprocessing.ipynb
│   ├── 02_Physics_Model_Calibration.ipynb
│   ├── 03_ML_DL_Model_Benchmarking.ipynb
│   ├── 04_Digital_Twin_Fault_Detection.ipynb
│   └── 05_SHAP_Interpretability_Journal_Figs.ipynb
│
└── results/                            # Publication Artifacts
    ├── figures/                        # High-resolution vector plots (300+ DPI)
    └── tables/                         # Comparative evaluation tables (LaTeX/Markdown)
```

---

## 🚀 Step-by-Step Execution Guide

### 1. Environment Setup
```bash
# Navigate to dataset directory
cd c:\Users\rAHUL\Downloads\Dataset\Dataset

# Create virtual environment
python -m venv venv
venv\Scripts\activate

# Install required Python packages
pip install numpy pandas matplotlib seaborn scikit-learn xgboost lightgbm torch shap
```

### 2. Implementation Workflow
1. Run Data Preprocessing (`preprocessing.py` or Notebook 01) to align weather sensors with 22 inverter data streams.
2. Formulate Physics-based PV model (`physics_model.py`) for theoretical reference curve $P_{\text{phys}}$.
3. Train XGBoost, LSTM, and GRU models (`ml_models.py` & `dl_models.py`) to predict actual output $P_{\text{actual}}$.
4. Run Digital Twin diagnostics (`digital_twin.py`) to compute residuals and flag faults.
5. Generate SHAP explanations (`explainability.py`) for paper figures.

---

## 🎓 Q1 Journal Publication Checklist

- [x] **Novelty**: Fusing first-principles PV physics with deep sequence models (LSTM/GRU) and Explainable AI (SHAP) for digital twins.
- [x] **Data Integrity**: Unified cleaning pipeline handling dual-plant multi-inverter time-series datasets.
- [x] **Benchmarking**: Evaluation across metrics ($RMSE, MAE, MAPE, R^2$) with multi-model comparison.
- [x] **Digital Twin**: Virtual plant shadowing with real-time fault diagnostic capability.
- [x] **Explainability**: Model interpretability plots meeting high Q1 journal reviewer standards.

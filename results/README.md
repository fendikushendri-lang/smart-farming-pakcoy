# Quantitative Evaluation Results: Smart Pakcoy AI

This directory contains the verified, quantitative offline evaluation results for the **Smart Pakcoy AI - Monitoring & Irigasi Cerdas** research project.
All values are deterministically reproducible via `python evaluate.py`.

## Research Metadata
- **Authors:** Rajwaa Kahfi Naros, Tengku Muhammad Dimas Prayoga, Hendri Kus Fendi
- **Affiliation:** STMIK KAPUTAMA, Binjai, Indonesia
- **Crop:** Pakcoy (*Brassica rapa* L. subsp. *chinensis*)
- **Nature of System:** Research Prototype (Standardized IoT Telemetry Simulation, Scikit-Learn Machine Learning Models)

---

## 1. Growth Stage Image Classification
- **Model:** Botanical Feature-Based Ensemble Classifier (RandomForest + ExtraTrees on 61 Spectral/ExG/Sobel features)
- **Dataset:** 121 authentic field photographs across 3 growth stages:
  - `Masa_Pertumbuhan` (Vegetative): 36 images
  - `Mendekati_Panen` (Pre-Harvest): 37 images
  - `Siap_Panen` (Harvest-Ready): 48 images
  - Total Unique Plant/Burst Groups: 107 groups
- **Validation Protocol:** Stratified Group 5-Fold Cross Validation (plants/bursts from the same session are strictly constrained to the same fold to prevent data leakage).
- **Results:**
  - **Fold-Averaged Metrics (Mean +/- SD across 5 folds):**
    - Accuracy: **91.83% +/- 6.13%**
    - Macro Precision: **92.04% +/- 6.55%**
    - Macro Recall: **91.57% +/- 6.13%**
    - Macro F1-Score: **91.56% +/- 6.30%**
  - **Pooled Metrics (Directly from 121-sample Aggregate Confusion Matrix):**
    - Overall Pooled Accuracy: **91.74%**
    - Vegetative (Stage 1): Precision = 94.44%, Recall = 94.44%, F1 = 94.44%
    - Pre-Harvest (Stage 2): Precision = 88.57%, Recall = 83.78%, F1 = 86.11%
    - Harvest-Ready (Stage 3): Precision = 92.00%, Recall = 95.83%, F1 = 93.88%
- **Artifact Plot:** `results/confusion_matrix.png` (English labels, 300 DPI, publication format)

---

## 2. 12-Step-Ahead Time-Series Forecasting (~5.1 Hours Horizon)
- **Model:** Multi-Output Ridge Regression (`Ridge(alpha=1.0)` on 12-step lag inputs)
- **Timing & Timestep Verification:**
  - Database contains 40 readings per day (06:00 to 22:30 -> ~25.4 minutes per interval).
  - 12 timesteps = 12 * 25.38 min = **~5.1 hours horizon ahead** (NOT 4 days).
- **Split Protocol:** Chronological Time-Based Split (Train: Days 1–32 / 80%, Test: Days 33–40 / 20%). Evaluated across **ALL 297 test sliding windows** (3,564 forecast steps).
- **Quantitative Comparison Across All Test Windows:**
  - **Soil Moisture (%):**
    - Ridge Forecaster: MAE = **1.8081**, RMSE = **2.4498**, R² = **0.3681**
    - Baseline 1 (Naive Persistence, $t_0$): MAE = 2.9553, RMSE = 3.9211, R² = -0.6187
    - Baseline 2 (12-Step Moving Average): MAE = 3.7735, RMSE = 4.2857, R² = -0.9337
    - *Finding:* Model substantially outperforms both naive persistence and moving average baselines.
  - **Ambient Temperature (°C):**
    - Ridge Forecaster: MAE = **0.3763**, RMSE = **0.4707**, R² = **0.9076**
    - Baseline 1 (Naive Persistence, $t_0$): MAE = 1.3467, RMSE = 1.6599, R² = -0.1494
    - Baseline 2 (12-Step Moving Average): MAE = 1.9701, RMSE = 2.2608, R² = -1.1323
    - *Finding:* Model accurately captures diurnal temperature oscillation, whereas both baselines yield negative R².
  - **Plant Maturity Index (%):**
    - Ridge Forecaster (Raw): MAE = 0.7002, RMSE = 0.8544, R² = 0.9056
    - Baseline 1 (Naive Persistence, $t_0$): MAE = **0.3581**, RMSE = **0.5778**, R² = **0.9568**
    - Baseline 2 (12-Step Moving Average): MAE = 0.4543, RMSE = 0.6731, R² = 0.9414
    - Ablation with Monotonic Heuristic: MAE = 2.2554, RMSE = 2.5730, R² = 0.1438
    - *Honest Scientific Assessment:* Neither the raw regression model nor the monotonic post-processing beats the naive persistence baseline for maturity. In the simulated telemetry, maturity follows a deterministic sigmoid of day/step. In the test set (Days 33–40), plants have reached the asymptotic plateau (>95%), where the true increment is nearly zero. Hence, repeating the latest observed value ($t_0$) is exceptionally strong. Monotonic post-processing was introduced solely to prevent unphysical negative growth in the user interface, but acts as an artificial positive drift on a flat plateau, increasing error.
- **Artifact Plot:** `results/forecast_vs_actual.png` (English labels, 300 DPI, representative exemplary test window)

---

## 3. Pump Control Simulation Verification
- **Framework:** Verification of closed-loop pump control logic in simulated soil telemetry (1,600 observations across 40 days in `pakcoy_smart_farming.db`).
- **Scenarios Compared:**
  1. **Automated Closed-Loop Pump Control (Moisture-Triggered, <50%):**
     - Optimal zone retention (50%–65%): **100.0%**
     - Total pump activations: **92 cycles** (~2.3 activations/day)
     - Mean moisture: **55.22% +/- 3.02%** (Range: 50.0% to 61.9%)
  2. **Scheduled Timer Irrigation Baseline (Twice Daily at 07:00 & 16:00):**
     - Optimal zone retention: **1.06%**
     - Total irrigation events: **80 events**
     - Mean moisture: **71.96% +/- 2.37%** (Range: 57.7% to 75.0%)
  3. **Counterfactual Without Irrigation (Open-Loop Evapotranspiration Decay):**
     - Optimal zone retention: **1.56%**
     - Time to breach critical threshold (<50%): **15.0 hours** (~Day 1.6)
     - Mean moisture: **12.36% +/- 8.39%**
- **Artifact Plot:** `results/pump_simulation.png` (English labels, 300 DPI, optimal zone shading)

---

## How to Reproduce
Run the evaluation script in Python:
```bash
python evaluate.py
```
All numbers and graphics will be regenerated deterministically.

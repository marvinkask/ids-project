# Can We Predict Where Rats Will Be Reported in New York City?

**Course:** LTAT.02.002 Introduction to Data Science — Autumn 2026 (University of Tartu)  
**Authors:** *Eliise Kiisler, Marvin Kask, Nansen Palo*  
**Group ID:** *H2*  

---

## 1. Motivation and Goal

New York City receives tens of thousands of rodent-related 311 service requests each year, placing continuous demand on municipal pest control and sanitation teams. Rather than reacting to complaints after they accumulate, anticipating where and when reporting volumes will surge can help agencies allocate inspection and mitigation resources proactively.

The goal of this project is to forecast **monthly rodent-related 311 complaint counts across 500 m × 500 m grid cells** in New York City using historical spatio-temporal patterns. Following the CRISP-DM methodology, we evaluate whether a machine-learning model trained on spatial coordinates, recent reporting history, and seasonal cycles outperforms a seasonal-naive baseline on an unseen 12-month forecast horizon (October 2025 – September 2026).

---

## 2. Dataset and Preprocessing

The analysis uses the **NYC 311 Service Requests** dataset (`311_Service_Requests_from_2020_to_Present_20261030.csv`), filtered to requests where `Problem (formerly Complaint Type) == "Rodent"`.

### Data Preparation Pipeline
1. **Cleaning & Filtering:** From 243,650 raw rodent requests, we remove rows missing timestamps or coordinates, records outside NYC's bounding box (`40.4°–41.0° N`, `-74.3° to -73.6° W`), rows without one of the five NYC boroughs, and records from October 2026 (excluded because the October 30 extract ends mid-month), retaining **239,567 valid complaints**.
2. **Metric Spatial Projection:** Coordinates are reprojected from WGS84 (`EPSG:4326`) to UTM Zone 18N (`EPSG:32618`) so the city can be partitioned into true metric **500 m × 500 m** grid cells.
3. **Leakage-Free Spatial Support:** Active grid cells (**2,707 cells**) are defined strictly from complaints occurring *before* the test period (`< 2025-10-01`). All active cells are expanded across every complete month from January 2020 to September 2026, with zero-complaint months explicitly filled as `0`.
4. **Feature Engineering:** For each cell-month, we compute:
   * Spatial cell-center coordinates in kilometers (`X_km`, `Y_km`)
   * Past monthly complaint counts (`Lag_1`, `Lag_2`, `Lag_3`, `Lag_12`)
   * Shifted 3-month rolling average (`Rolling_Mean_3`, computed strictly from prior months)
   * Cyclical calendar month encodings (`Month_Sin`, `Month_Cos`)
5. **Chronological Train/Test Split:**
   * **Training set:** January 2021 – September 2025 (`154,299` cell-month observations)
   * **Test set:** October 2025 – September 2026 (`32,484` cell-month observations)

---

## 3. Modeling and Key Results

We compare a **Spatial Random Forest Regressor** (`n_estimators=80`, `max_depth=18`, `min_samples_leaf=3`, `random_state=42`) against a **Seasonal-Naive Baseline** that predicts each cell will receive the same complaint count as 12 months earlier (`Lag_12`).

| Model | Test MAE (complaints/cell-month) | Test RMSE | Test $R^2$ |
| :--- | :---: | :---: | :---: |
| **Seasonal-Naive Baseline (`Lag_12`)** | 1.008 | 3.812 | -1.400 |
| **Spatial Random Forest** | **0.743** | **1.968** | **0.361** |

* The Spatial Random Forest reduces test MAE by **26.3%** and cuts RMSE nearly in half compared to the seasonal-naive baseline.
* **Key Limitation:** 311 requests reflect *human reporting behavior* as well as underlying rodent activity, and restricting the spatial grid to pre-October 2025 active cells prevents the model from discovering brand-new hotspots in previously quiet areas.

---

## 4. Repository Structure

```text
├── IDS2026_HW10zip.ipynb                   # Main Jupyter Notebook containing data preparation, modeling, evaluation, and figures
├── spatial_grid_test_year_predictions.csv  # Exported cell-level observed vs. predicted 12-month totals (Oct 2025 – Sep 2026)
├── poster.pdf                              # Final project poster (to be added before final submission)
└── README.md                               # Project documentation and reproduction instructions
```

*(Note: Due to file size constraints, the raw NYC 311 CSV extract `311_Service_Requests_from_2020_to_Present_20261030.csv` is not tracked in Git; see instructions below to obtain and run the pipeline.)*

---

## 5. How to Reproduce the Analysis

### Prerequisites
* Python 3.10+
* Required Python packages:
  ```bash
  pip install numpy pandas matplotlib scikit-learn pyproj jupyter
  ```

### Steps to Run
1. **Clone the repository:**
   ```bash
   git clone https://github.com/marvinkask/ids-project.git
   cd ids-project
   ```
2. **Download the dataset:**
   Obtain the NYC 311 Service Requests CSV export (`311_Service_Requests_from_2020_to_Present_20261030.csv`, filtered by "created date" from 2020-01-01 to 2026-10-30 and "Problem (formerly Complaint Type)" == "Rodent" from [NYC Open Data](https://data.cityofnewyork.us/)) and place it in the root directory of the repository.
3. **Execute the notebook:**
   Open `IDS2026_HW10zip.ipynb` in Jupyter Notebook or JupyterLab and select **Kernel > Restart & Run All**.
4. **Outputs:**
   Running all cells reproduces all audit tables, model evaluation metrics, diagnostic plots, spatial maps, and regenerates `spatial_grid_test_year_predictions.csv`.
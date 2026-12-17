# Practical CAT — ML Segmentation Web & Mobile Portal

Deployment of both clustering models from the Practical CAT notebooks as a FastAPI REST API + responsive web/mobile application:

1. **Question 1 — Isoko Supermarket Customer Segmentation** (`Q1_Isoko_Customer_Segmentation.ipynb`)
   - Features: `Age`, `MonthlyIncome_RWF`, `VisitsPerMonth`, `AvgBasket_RWF`, `MoMoPayment_Percent`, `Distance_km`, `Membership_Months`
   - Pipeline: Median imputation -> `StandardScaler` -> `KMeans (k=3)` + `PCA (2D)`
2. **Question 2 — Rwanda Agriculture SAS Season A Plot Segmentation** (`Question2_Rwanda_Agriculture_SAS/notebook/Q2_Rwanda_SAS_Agriculture_Segmentation_V2.ipynb`)
   - Features: `CropCover_Percent`, `PlantDensity_Index`, `AntiErosion`, `Agroforestry`, `LandConsolidation`
   - Pipeline: Mode imputation -> `StandardScaler` -> `KMeans (k=4)` + `PCA (2D)`

## Project Structure

- `train_and_export_models.py` — Trains both pipelines from the raw CSVs, verifies 100% agreement with the notebook outputs, and exports `models/*.joblib`.
- `app/main.py` — FastAPI server providing REST endpoints (`/api/health`, `/api/models/info`, `/api/predict/q1`, `/api/predict/q2`, `/api/predict/q1/batch`, `/api/predict/q2/batch`) and Swagger docs (`/docs`).
- `app/static/` — Mobile-first responsive web UI with live segment prediction, centroid affinity breakdown, interactive 2D PCA cluster map, and CSV batch scoring.
- `tests/test_deployment.py` — Automated pytest suite covering model prediction and batch CSV scoring.

## How to Run

1. **(Optional) Re-export serialized models:**
   ```bash
   python train_and_export_models.py
   ```
2. **Start the Web App & API server:**
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8000
   ```
3. **Open in browser:**
   - Web & Mobile UI: `http://127.0.0.1:8000`
   - Interactive API Docs (Swagger): `http://127.0.0.1:8000/docs`
   - **Open on a mobile phone (same Wi-Fi):** use your computer's local IP address, e.g., `http://<your-local-ip>:8000`

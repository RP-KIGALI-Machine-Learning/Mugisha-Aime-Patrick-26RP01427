"""Automated tests for the Q1 & Q2 FastAPI deployment."""

from pathlib import Path
from fastapi.testclient import TestClient

from app.main import app

ROOT = Path(__file__).resolve().parent.parent


def test_health_and_models_info():
    with TestClient(app) as client:
        res = client.get("/api/health")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "ok"
        assert "q1" in body["models_loaded"]
        assert "q2" in body["models_loaded"]

        info = client.get("/api/models/info")
        assert info.status_code == 200
        info_json = info.json()
        assert info_json["q1"]["metrics"]["n_clusters"] == 3
        assert info_json["q2"]["metrics"]["n_clusters"] == 4


def test_homepage_served():
    with TestClient(app) as client:
        res = client.get("/")
        assert res.status_code == 200
        assert "Practical CAT" in res.text


def test_q1_single_predictions():
    with TestClient(app) as client:
        premium = client.post(
            "/api/predict/q1",
            json={
                "Age": 46,
                "MonthlyIncome_RWF": 910000,
                "VisitsPerMonth": 5,
                "AvgBasket_RWF": 52000,
                "MoMoPayment_Percent": 68,
                "Distance_km": 6.5,
                "Membership_Months": 36,
            },
        )
        assert premium.status_code == 200
        assert premium.json()["segment_name"] == "Premium stock-up shoppers"

        topup = client.post(
            "/api/predict/q1",
            json={
                "Age": 51,
                "MonthlyIncome_RWF": 225000,
                "VisitsPerMonth": 16,
                "AvgBasket_RWF": 6200,
                "MoMoPayment_Percent": 23,
                "Distance_km": 1.0,
                "Membership_Months": 52,
            },
        )
        assert topup.status_code == 200
        assert topup.json()["segment_name"] == "Frequent neighbourhood top-up shoppers"


def test_q2_single_predictions():
    with TestClient(app) as client:
        conservation = client.post(
            "/api/predict/q2",
            json={
                "CropCover_Percent": 93,
                "PlantDensity_Index": 93,
                "AntiErosion": 1,
                "Agroforestry": 0,
                "LandConsolidation": 1,
            },
        )
        assert conservation.status_code == 200
        assert conservation.json()["segment_name"] == "Conservation-leading plots"

        low_cons = client.post(
            "/api/predict/q2",
            json={
                "CropCover_Percent": 54,
                "PlantDensity_Index": 60,
                "AntiErosion": 0,
                "Agroforestry": 0,
                "LandConsolidation": 0,
            },
        )
        assert low_cons.status_code == 200
        assert low_cons.json()["segment_name"] == "Low-conservation priority plots"


def test_batch_csv_endpoints():
    q1_csv = ROOT / "data" / "isoko_customers.csv"
    q2_csv = (
        ROOT
        / "Question2_Rwanda_Agriculture_SAS"
        / "data"
        / "rwanda_sas_seasonA_plots.csv"
    )
    with TestClient(app) as client:
        with open(q1_csv, "rb") as f:
            r1 = client.post("/api/predict/q1/batch", files={"file": ("isoko.csv", f, "text/csv")})
        assert r1.status_code == 200
        assert r1.json()["total_rows"] == 305
        assert "SegmentName" in r1.json()["csv_content"]

        with open(q2_csv, "rb") as f:
            r2 = client.post("/api/predict/q2/batch", files={"file": ("plots.csv", f, "text/csv")})
        assert r2.status_code == 200
        assert r2.json()["total_rows"] == 900
        assert "SegmentName" in r2.json()["csv_content"]


def test_invalid_batch_columns():
    with TestClient(app) as client:
        res = client.post(
            "/api/predict/q1/batch",
            files={"file": ("bad.csv", b"colA,colB\n1,2\n", "text/csv")},
        )
        assert res.status_code == 400
        assert "Missing required feature columns" in res.json()["detail"]

"""FastAPI deployment server for Q1 (Isoko) and Q2 (Rwanda SAS) models."""

from __future__ import annotations

import io
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
STATIC_DIR = Path(__file__).resolve().parent / "static"

MODEL_FILES = {
    "q1": MODELS_DIR / "q1_isoko_model.joblib",
    "q2": MODELS_DIR / "q2_rwanda_sas_model.joblib",
}


class Q1CustomerInput(BaseModel):
    """Input features for Q1 Isoko customer segmentation."""

    Age: float = Field(..., ge=15, le=100, description="Customer age in years")
    MonthlyIncome_RWF: float = Field(..., ge=0, description="Monthly income in RWF")
    VisitsPerMonth: float = Field(..., ge=0, le=100, description="Store visits per month")
    AvgBasket_RWF: float = Field(..., ge=0, description="Average basket value in RWF")
    MoMoPayment_Percent: float = Field(
        ..., ge=0, le=100, description="Percentage of payments made via Mobile Money (0-100)"
    )
    Distance_km: float = Field(..., ge=0, le=100, description="Distance from store in km")
    Membership_Months: float = Field(
        ..., ge=0, le=240, description="Loyalty membership tenure in months"
    )


class Q2PlotInput(BaseModel):
    """Input features for Q2 Rwanda Agriculture SAS Season A plot segmentation."""

    CropCover_Percent: float = Field(..., ge=0, le=100, description="Crop cover percentage (0-100)")
    PlantDensity_Index: float = Field(..., ge=0, le=300, description="Plant density index")
    AntiErosion: int = Field(..., ge=0, le=1, description="Anti-erosion practices present (0 or 1)")
    Agroforestry: int = Field(..., ge=0, le=1, description="Agroforestry present (0 or 1)")
    LandConsolidation: int = Field(
        ..., ge=0, le=1, description="Land consolidation practiced (0 or 1)"
    )


def _load_bundles() -> dict[str, dict[str, Any]]:
    bundles: dict[str, dict[str, Any]] = {}
    for key, path in MODEL_FILES.items():
        if not path.exists():
            raise FileNotFoundError(
                f"Model bundle missing at {path}. Run `python train_and_export_models.py` first."
            )
        bundles[key] = joblib.load(path)
    return bundles


def _softmax_affinities(distances: np.ndarray) -> np.ndarray:
    """Convert centroid Euclidean distances to normalized similarity scores (0-100%)."""
    logits = -distances
    logits = logits - np.max(logits, axis=1, keepdims=True)
    exp_vals = np.exp(logits)
    probs = exp_vals / np.sum(exp_vals, axis=1, keepdims=True)
    return probs * 100.0


def score_dataframe(bundle: dict[str, Any], df_input: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Run imputation, scaling, KMeans prediction, and PCA projection on a dataframe."""
    features: list[str] = bundle["features"]
    defaults: dict[str, float] = bundle["imputation_defaults"]

    missing_cols = [col for col in features if col not in df_input.columns]
    if missing_cols:
        raise HTTPException(
            status_code=400,
            detail=f"Missing required feature columns: {', '.join(missing_cols)}",
        )

    X_df = df_input[features].copy()
    for col in features:
        X_df[col] = pd.to_numeric(X_df[col], errors="coerce").fillna(defaults[col])

    X_scaled = bundle["scaler"].transform(X_df)
    clusters = bundle["kmeans"].predict(X_scaled)
    distances = bundle["kmeans"].transform(X_scaled)
    affinities = _softmax_affinities(distances)
    pca_coords = bundle["pca"].transform(X_scaled)

    segments = bundle["segments"]
    result_df = df_input.copy()
    result_df["Cluster"] = clusters.astype(int)
    result_df["SegmentName"] = [segments[int(c)]["name"] for c in clusters]
    result_df["RecommendedAction"] = [segments[int(c)]["action"] for c in clusters]
    result_df["PC1"] = np.round(pca_coords[:, 0], 4)
    result_df["PC2"] = np.round(pca_coords[:, 1], 4)

    return result_df, distances, affinities, pca_coords


def predict_single(bundle: dict[str, Any], values: dict[str, Any]) -> dict[str, Any]:
    """Score a single customer or plot record and return rich prediction details."""
    df_row = pd.DataFrame([values])
    scored, distances, affinities, pca_coords = score_dataframe(bundle, df_row)

    cluster_id = int(scored["Cluster"].iloc[0])
    segment_info = bundle["segments"][cluster_id]

    cluster_breakdown = []
    for cid, seg in sorted(bundle["segments"].items()):
        cluster_breakdown.append(
            {
                "cluster": cid,
                "segment_name": seg["name"],
                "color": seg["color"],
                "distance": round(float(distances[0, cid]), 4),
                "affinity_percent": round(float(affinities[0, cid]), 1),
            }
        )
    cluster_breakdown.sort(key=lambda item: item["distance"])

    return {
        "model_id": bundle["model_id"],
        "cluster": cluster_id,
        "segment_name": segment_info["name"],
        "summary": segment_info["summary"],
        "recommended_action": segment_info["action"],
        "color": segment_info["color"],
        "confidence_percent": round(float(affinities[0, cluster_id]), 1),
        "pca": {
            "pc1": round(float(pca_coords[0, 0]), 4),
            "pc2": round(float(pca_coords[0, 1]), 4),
        },
        "centroid_raw": segment_info["centroid_raw"],
        "cluster_breakdown": cluster_breakdown,
    }


async def predict_batch_csv(bundle: dict[str, Any], file: UploadFile) -> dict[str, Any]:
    """Score an uploaded CSV file and return segment counts, preview rows, and CSV text."""
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a valid .csv file.")

    raw_bytes = await file.read()
    try:
        df_input = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {exc}") from exc

    if df_input.empty:
        raise HTTPException(status_code=400, detail="Uploaded CSV contains no rows.")

    scored_df, _, _, _ = score_dataframe(bundle, df_input)
    counts = (
        scored_df.groupby(["Cluster", "SegmentName"])
        .size()
        .reset_index(name="Count")
        .sort_values("Cluster")
    )
    total = int(len(scored_df))
    segment_summary = [
        {
            "cluster": int(row["Cluster"]),
            "segment_name": str(row["SegmentName"]),
            "count": int(row["Count"]),
            "percent": round((int(row["Count"]) / total) * 100.0, 1),
            "color": bundle["segments"][int(row["Cluster"])]["color"],
            "recommended_action": bundle["segments"][int(row["Cluster"])]["action"],
        }
        for _, row in counts.iterrows()
    ]

    preview_cols = [
        c
        for c in (
            list(df_input.columns[:2])
            + ["Cluster", "SegmentName", "RecommendedAction", "PC1", "PC2"]
        )
        if c in scored_df.columns
    ]
    # Deduplicate column names while preserving order
    seen: set[str] = set()
    ordered_preview_cols = [c for c in preview_cols if not (c in seen or seen.add(c))]

    csv_buffer = io.StringIO()
    scored_df.to_csv(csv_buffer, index=False)

    return {
        "model_id": bundle["model_id"],
        "filename": file.filename,
        "total_rows": total,
        "segment_summary": segment_summary,
        "preview": scored_df[ordered_preview_cols].head(50).fillna("").to_dict(orient="records"),
        "csv_content": csv_buffer.getvalue(),
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load serialized scikit-learn model bundles on startup."""
    app.state.bundles = _load_bundles()
    yield


app = FastAPI(
    title="Practical CAT — ML Segmentation Deployment",
    description=(
        "Production REST API & responsive web/mobile portal for Question 1 "
        "(Isoko Supermarket Customer Segmentation) and Question 2 "
        "(Rwanda Agriculture SAS Season A Plot Segmentation)."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def _get_bundle(model_key: str) -> dict[str, Any]:
    bundles = getattr(app.state, "bundles", None)
    if bundles is None:
        bundles = _load_bundles()
        app.state.bundles = bundles
    if model_key not in bundles:
        raise HTTPException(status_code=404, detail=f"Unknown model '{model_key}'")
    return bundles[model_key]


@app.get("/", include_in_schema=False)
def serve_home():
    """Serve the responsive web/mobile application."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    """Return service status and loaded model metrics."""
    q1 = _get_bundle("q1")
    q2 = _get_bundle("q2")
    return {
        "status": "ok",
        "models_loaded": {
            "q1": q1["title"],
            "q2": q2["title"],
        },
    }


@app.get("/api/models/info")
def models_info() -> JSONResponse:
    """Return metadata, segments, feature ranges, presets, and PCA reference points."""
    payload = {}
    for key in ("q1", "q2"):
        b = _get_bundle(key)
        payload[key] = {
            "model_id": b["model_id"],
            "title": b["title"],
            "subtitle": b["subtitle"],
            "features": b["features"],
            "feature_ranges": b["feature_ranges"],
            "metrics": b["metrics"],
            "segments": [b["segments"][c] for c in sorted(b["segments"])],
            "centroids_2d": b["centroids_2d"],
            "reference_points": b["reference_points"],
            "presets": b["presets"],
        }
    return JSONResponse(content=payload)


@app.post("/api/predict/q1")
def predict_q1(payload: Q1CustomerInput) -> dict[str, Any]:
    """Predict segment for a single Isoko Supermarket customer."""
    return predict_single(_get_bundle("q1"), payload.model_dump())


@app.post("/api/predict/q1/batch")
async def predict_q1_batch(file: UploadFile = File(...)) -> dict[str, Any]:
    """Batch-segment customers from an uploaded CSV file."""
    return await predict_batch_csv(_get_bundle("q1"), file)


@app.post("/api/predict/q2")
def predict_q2(payload: Q2PlotInput) -> dict[str, Any]:
    """Predict segment for a single Rwanda Agriculture SAS Season A plot."""
    return predict_single(_get_bundle("q2"), payload.model_dump())


@app.post("/api/predict/q2/batch")
async def predict_q2_batch(file: UploadFile = File(...)) -> dict[str, Any]:
    """Batch-segment agricultural plots from an uploaded CSV file."""
    return await predict_batch_csv(_get_bundle("q2"), file)

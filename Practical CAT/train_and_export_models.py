"""Train and export Q1 (Isoko Customer) and Q2 (Rwanda Agriculture SAS) models.

Reproduces the exact preprocessing, StandardScaler, KMeans, and PCA(2) pipelines
from the project notebooks and serializes production bundles with joblib.
"""

from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"


def build_q1_bundle() -> dict:
    """Train and package the Q1 Isoko Customer Segmentation model."""
    random_state = 42
    df_raw = pd.read_csv(ROOT / "data" / "isoko_customers.csv")
    df = df_raw.drop_duplicates(subset=["CustomerID"], keep="first").reset_index(drop=True)

    features = [
        "Age",
        "MonthlyIncome_RWF",
        "VisitsPerMonth",
        "AvgBasket_RWF",
        "MoMoPayment_Percent",
        "Distance_km",
        "Membership_Months",
    ]

    medians = {col: float(df[col].median()) for col in features}
    for col in ["Age", "MonthlyIncome_RWF", "Distance_km"]:
        df[col] = df[col].fillna(medians[col])

    X = df[features].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Select k using the notebook's elbow/silhouette rule
    ks = list(range(2, 11))
    silhouettes = [
        silhouette_score(
            X_scaled,
            KMeans(n_clusters=k, random_state=random_state, n_init=20).fit_predict(X_scaled),
        )
        for k in ks
    ]
    best_k_sil = ks[int(np.argmax(silhouettes))]
    chosen_k = int(best_k_sil) if best_k_sil in (3, 4) else 3
    sil_at_3 = silhouettes[ks.index(3)]
    if best_k_sil != 3 and (silhouettes[ks.index(best_k_sil)] - sil_at_3) < 0.02:
        chosen_k = 3

    kmeans = KMeans(n_clusters=chosen_k, random_state=random_state, n_init=20)
    df["Cluster_KM"] = kmeans.fit_predict(X_scaled)

    hier = AgglomerativeClustering(n_clusters=chosen_k, linkage="ward")
    hc_labels = hier.fit_predict(X_scaled)
    ari = float(adjusted_rand_score(df["Cluster_KM"], hc_labels))
    sil = float(silhouette_score(X_scaled, df["Cluster_KM"]))

    pca2 = PCA(n_components=2, random_state=random_state)
    coords = pca2.fit_transform(X_scaled)

    means = df.groupby("Cluster_KM")[features].mean()
    income_rank = means["MonthlyIncome_RWF"].rank(ascending=False)
    visits_rank = means["VisitsPerMonth"].rank(ascending=False)
    basket_rank = means["AvgBasket_RWF"].rank(ascending=False)

    segments: dict[int, dict] = {}
    for c in means.index:
        c_int = int(c)
        row = means.loc[c]
        if income_rank.loc[c] == 1 and basket_rank.loc[c] == 1:
            name = "Premium stock-up shoppers"
            summary = "Highest income and largest baskets; fewer but bigger trips"
            action = "Offer premium / bulk promotions, home delivery, and loyalty tier upgrades"
            color = "#0f766e"
        elif visits_rank.loc[c] == 1:
            name = "Frequent neighbourhood top-up shoppers"
            summary = "Many visits, smaller baskets, live closer to the shop"
            action = "Push frequent small MoMo vouchers, fresh-food deals, and SMS reminders"
            color = "#d97706"
        else:
            name = "Value-conscious digital shoppers"
            summary = "Moderate spend with relatively high MoMo usage and mid-range visits"
            action = "Target mobile-money cashback and mid-price assortment promotions"
            color = "#2563eb"

        segments[c_int] = {
            "cluster": c_int,
            "name": name,
            "summary": summary,
            "action": action,
            "size": int((df["Cluster_KM"] == c).sum()),
            "color": color,
            "centroid_raw": {f: round(float(row[f]), 2) for f in features},
        }

    feature_ranges = {
        f: {
            "min": float(df[f].min()),
            "max": float(df[f].max()),
            "median": float(df[f].median()),
            "mean": float(df[f].mean()),
        }
        for f in features
    }

    reference_points = [
        {
            "id": str(df.loc[i, "CustomerID"]),
            "cluster": int(df.loc[i, "Cluster_KM"]),
            "segment": segments[int(df.loc[i, "Cluster_KM"])]["name"],
            "pc1": round(float(coords[i, 0]), 4),
            "pc2": round(float(coords[i, 1]), 4),
        }
        for i in range(len(df))
    ]

    centroid_pca = pca2.transform(kmeans.cluster_centers_)
    centroids_2d = [
        {
            "cluster": int(c),
            "segment": segments[int(c)]["name"],
            "pc1": round(float(centroid_pca[c, 0]), 4),
            "pc2": round(float(centroid_pca[c, 1]), 4),
        }
        for c in range(chosen_k)
    ]

    return {
        "model_id": "q1_isoko",
        "title": "Isoko Supermarket Customer Segmentation",
        "subtitle": "K-Means clustering on 300 unique customer profiles (Question 1)",
        "features": features,
        "imputation_defaults": medians,
        "scaler": scaler,
        "kmeans": kmeans,
        "pca": pca2,
        "n_clusters": chosen_k,
        "segments": segments,
        "feature_ranges": feature_ranges,
        "reference_points": reference_points,
        "centroids_2d": centroids_2d,
        "metrics": {
            "n_samples": int(len(df)),
            "n_clusters": chosen_k,
            "silhouette_score": round(sil, 4),
            "ari_vs_hierarchical": round(ari, 4),
            "pca_variance_explained": [
                round(float(v), 4) for v in pca2.explained_variance_ratio_
            ],
        },
        "presets": [
            {
                "label": "Premium Stock-Up",
                "values": {
                    "Age": 46,
                    "MonthlyIncome_RWF": 910000,
                    "VisitsPerMonth": 5,
                    "AvgBasket_RWF": 52000,
                    "MoMoPayment_Percent": 68,
                    "Distance_km": 6.5,
                    "Membership_Months": 36,
                },
            },
            {
                "label": "Digital Value Shopper",
                "values": {
                    "Age": 30,
                    "MonthlyIncome_RWF": 245000,
                    "VisitsPerMonth": 5,
                    "AvgBasket_RWF": 11000,
                    "MoMoPayment_Percent": 68,
                    "Distance_km": 2.8,
                    "Membership_Months": 19,
                },
            },
            {
                "label": "Neighbourhood Top-Up",
                "values": {
                    "Age": 51,
                    "MonthlyIncome_RWF": 225000,
                    "VisitsPerMonth": 16,
                    "AvgBasket_RWF": 6200,
                    "MoMoPayment_Percent": 23,
                    "Distance_km": 1.0,
                    "Membership_Months": 52,
                },
            },
        ],
    }


def build_q2_bundle() -> dict:
    """Train and package the Q2 Rwanda Agriculture SAS Plot Segmentation model."""
    random_state = 7
    df_raw = pd.read_csv(
        ROOT / "Question2_Rwanda_Agriculture_SAS" / "data" / "rwanda_sas_seasonA_plots.csv"
    )
    df = df_raw[df_raw["Province"].astype(str) != "0"].reset_index(drop=True)

    features = [
        "CropCover_Percent",
        "PlantDensity_Index",
        "AntiErosion",
        "Agroforestry",
        "LandConsolidation",
    ]
    binary_features = ["AntiErosion", "Agroforestry", "LandConsolidation"]
    defaults: dict[str, float] = {}
    for col in features:
        if col in binary_features:
            mode_val = float(df[col].mode().iloc[0])
            defaults[col] = mode_val
            df[col] = df[col].fillna(mode_val)
        else:
            defaults[col] = float(df[col].median())
            df[col] = df[col].fillna(defaults[col])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[features])

    best_k = 4
    kmeans = KMeans(n_clusters=best_k, random_state=random_state, n_init=25)
    df["Cluster"] = kmeans.fit_predict(X_scaled)

    hc_labels = AgglomerativeClustering(n_clusters=best_k, linkage="ward").fit_predict(X_scaled)
    ari = float(adjusted_rand_score(df["Cluster"], hc_labels))
    sil = float(silhouette_score(X_scaled, df["Cluster"]))

    pca2 = PCA(n_components=2, random_state=random_state)
    coords = pca2.fit_transform(X_scaled)

    means = df.groupby("Cluster")[features].mean()
    score = means["AntiErosion"] + means["Agroforestry"] + means["LandConsolidation"]
    cover = means["CropCover_Percent"]
    ordered = score.sort_values().index.tolist()

    label_plan = [
        (
            "Low-conservation priority plots",
            "Minimal anti-erosion protection with moderate crop cover and low consolidation",
            "Deploy terracing/water-channel kits and soil-conservation training first",
            "#dc2626",
        ),
        (
            "Partial-practice transition plots",
            "Lower crop cover and plant density despite partial conservation practices",
            "Bundle agroforestry seedlings with consolidation advisory visits",
            "#d97706",
        ),
        (
            "High-cover production plots",
            "Strong crop cover, dense planting, and near-universal anti-erosion measures",
            "Support yield-enhancing inputs and post-harvest handling",
            "#2563eb",
        ),
        (
            "Conservation-leading plots",
            "Highest crop cover, dense stands, anti-erosion, and full land consolidation",
            "Use as demonstration farms and market-linkage champions",
            "#15803d",
        ),
    ]

    names: dict[int, tuple[str, str, str, str]] = {}
    names[int(ordered[0])] = label_plan[0]
    names[int(ordered[-1])] = label_plan[3]
    mid = sorted(ordered[1:-1], key=lambda c: cover.loc[c])
    if len(mid) >= 1:
        names[int(mid[0])] = label_plan[1]
    if len(mid) >= 2:
        names[int(mid[1])] = label_plan[2]
    for c in means.index:
        if int(c) not in names:
            names[int(c)] = label_plan[1]

    segments: dict[int, dict] = {}
    for c in means.index:
        c_int = int(c)
        row = means.loc[c]
        name, summary, action, color = names[c_int]
        segments[c_int] = {
            "cluster": c_int,
            "name": name,
            "summary": summary,
            "action": action,
            "size": int((df["Cluster"] == c).sum()),
            "color": color,
            "centroid_raw": {f: round(float(row[f]), 2) for f in features},
        }

    feature_ranges = {
        f: {
            "min": float(df[f].min()),
            "max": float(df[f].max()),
            "median": float(df[f].median()),
            "mean": float(df[f].mean()),
        }
        for f in features
    }

    reference_points = [
        {
            "id": str(df.loc[i, "PlotID"]),
            "cluster": int(df.loc[i, "Cluster"]),
            "segment": segments[int(df.loc[i, "Cluster"])]["name"],
            "pc1": round(float(coords[i, 0]), 4),
            "pc2": round(float(coords[i, 1]), 4),
        }
        for i in range(len(df))
    ]

    centroid_pca = pca2.transform(kmeans.cluster_centers_)
    centroids_2d = [
        {
            "cluster": int(c),
            "segment": segments[int(c)]["name"],
            "pc1": round(float(centroid_pca[c, 0]), 4),
            "pc2": round(float(centroid_pca[c, 1]), 4),
        }
        for c in range(best_k)
    ]

    return {
        "model_id": "q2_rwanda_sas",
        "title": "Rwanda Agriculture SAS Plot Segmentation",
        "subtitle": "K-Means clustering on 899 Season A agricultural plots (Question 2)",
        "features": features,
        "binary_features": binary_features,
        "imputation_defaults": defaults,
        "scaler": scaler,
        "kmeans": kmeans,
        "pca": pca2,
        "n_clusters": best_k,
        "segments": segments,
        "feature_ranges": feature_ranges,
        "reference_points": reference_points,
        "centroids_2d": centroids_2d,
        "metrics": {
            "n_samples": int(len(df)),
            "n_clusters": best_k,
            "silhouette_score": round(sil, 4),
            "ari_vs_hierarchical": round(ari, 4),
            "pca_variance_explained": [
                round(float(v), 4) for v in pca2.explained_variance_ratio_
            ],
        },
        "presets": [
            {
                "label": "Low-Conservation Priority",
                "values": {
                    "CropCover_Percent": 54,
                    "PlantDensity_Index": 60,
                    "AntiErosion": 0,
                    "Agroforestry": 0,
                    "LandConsolidation": 0,
                },
            },
            {
                "label": "Partial-Practice Transition",
                "values": {
                    "CropCover_Percent": 26,
                    "PlantDensity_Index": 27,
                    "AntiErosion": 1,
                    "Agroforestry": 1,
                    "LandConsolidation": 0,
                },
            },
            {
                "label": "High-Cover Production",
                "values": {
                    "CropCover_Percent": 85,
                    "PlantDensity_Index": 92,
                    "AntiErosion": 1,
                    "Agroforestry": 0,
                    "LandConsolidation": 0,
                },
            },
            {
                "label": "Conservation-Leading",
                "values": {
                    "CropCover_Percent": 93,
                    "PlantDensity_Index": 93,
                    "AntiErosion": 1,
                    "Agroforestry": 0,
                    "LandConsolidation": 1,
                },
            },
        ],
    }


def verify_against_notebook_csvs(q1_bundle: dict, q2_bundle: dict) -> None:
    """Verify trained bundles reproduce the notebook cluster assignments."""
    q1_csv = pd.read_csv(ROOT / "data" / "isoko_customers_clustered.csv")
    q1_scaled = q1_bundle["scaler"].transform(q1_csv[q1_bundle["features"]])
    q1_preds = q1_bundle["kmeans"].predict(q1_scaled)
    q1_match = float((q1_preds == q1_csv["Cluster_KM"].to_numpy()).mean())
    print(f"Q1 agreement with notebook clustered CSV: {q1_match * 100:.2f}%")

    q2_csv = pd.read_csv(
        ROOT
        / "Question2_Rwanda_Agriculture_SAS"
        / "data"
        / "rwanda_sas_seasonA_plots_clustered.csv"
    )
    q2_scaled = q2_bundle["scaler"].transform(q2_csv[q2_bundle["features"]])
    q2_preds = q2_bundle["kmeans"].predict(q2_scaled)
    q2_match = float((q2_preds == q2_csv["Cluster"].to_numpy()).mean())
    print(f"Q2 agreement with notebook clustered CSV: {q2_match * 100:.2f}%")


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    q1_bundle = build_q1_bundle()
    q2_bundle = build_q2_bundle()

    verify_against_notebook_csvs(q1_bundle, q2_bundle)

    q1_path = MODELS_DIR / "q1_isoko_model.joblib"
    q2_path = MODELS_DIR / "q2_rwanda_sas_model.joblib"
    joblib.dump(q1_bundle, q1_path)
    joblib.dump(q2_bundle, q2_path)
    print(f"Saved Q1 bundle -> {q1_path}")
    print(f"Saved Q2 bundle -> {q2_path}")


if __name__ == "__main__":
    main()

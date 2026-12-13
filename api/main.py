from pathlib import Path
import json

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

ROOT = Path(__file__).resolve().parent.parent

app = FastAPI(title="RedVoltage SDA API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# Select the best available dataset
# Select the best available dataset
def data_dir():
    for name in ("scaling_800", "out_pipeline", "out", "sample", "mock"):
        folder = ROOT / "data" / name

        if (folder / "objects.csv").exists():
            return name, folder

    raise HTTPException(
        status_code=500,
        detail="No dataset found."
    )


# Helper function to read CSV files
def read_csv_file(folder, filename):
    file_path = folder / filename

    if not file_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"{filename} is not available yet."
        )

    return pd.read_csv(file_path)


# Helper function to read JSON files
def read_json_file(folder, filename):
    file_path = folder / filename

    if not file_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"{filename} is not available yet."
        )

    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


# 1. Health check
@app.get("/api/health")
def health():
    name, _ = data_dir()

    return {
        "status": "ok",
        "dataset": name
    }


# 2. Get all objects
@app.get("/api/objects")
def objects(group: str | None = None):
    _, folder = data_dir()

    df = read_csv_file(folder, "objects.csv").fillna("")

    if group:
        df = df[df["group"].str.upper() == group.upper()]

    return df.to_dict(orient="records")


# 3. Get globe data
@app.get("/api/globe")
def globe():
    _, folder = data_dir()

    return read_json_file(folder, "globe_feed.json")


# 4. Get alerts with conjunction information
@app.get("/api/alerts")
def alerts(
    method: str | None = None,
    limit: int = 100,
    offset: int = 0
):
    if limit < 1 or limit > 1000 or offset < 0:
        raise HTTPException(
            status_code=400,
            detail="limit must be 1-1000 and offset must be non-negative."
        )
    alert_folder = ROOT / "data" / "out_pipeline" / "intel_output"
    conjunction_folder = ROOT / "data" / "out_pipeline" / "intel_input"

    alert_df = read_csv_file(alert_folder, "alerts.csv")
    conjunction_df = read_csv_file(conjunction_folder, "conjunctions.csv")

    required_alert_columns = [
        "alert_id", "conj_id", "method", "status",
        "risk_score", "first_flag_sec", "lead_time_min"
    ]

    required_conjunction_columns = [
        "conj_id", "mode", "decision_t_sec", "obj_a", "obj_b",
        "tca_sec", "miss_km_est", "rel_speed_kms",
        "sigma_km", "p_within_1km"
    ]

    for column in required_alert_columns:
        if column not in alert_df.columns:
            raise HTTPException(
                status_code=500,
                detail=f"Missing column in alerts.csv: {column}"
            )

    for column in required_conjunction_columns:
        if column not in conjunction_df.columns:
            raise HTTPException(
                status_code=500,
                detail=f"Missing column in conjunctions.csv: {column}"
            )

    if method:
        alert_df = alert_df[
            alert_df["method"].str.upper() == method.upper()
        ]

    result = alert_df.merge(
        conjunction_df,
        on="conj_id",
        how="left"
    )

    result = result.sort_values(
        by="risk_score",
        ascending=False
        )

    result = result.fillna("")

    total = len(result)
    page = result.iloc[offset:offset + limit]
    
    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "count": len(page),
        "alerts": page.to_dict(orient="records")
    }


# 5. Explain a particular alert
@app.get("/api/alerts/{alert_id}/explain")
def explain_alert(alert_id: str):
    _, folder = data_dir()

    explanations = read_json_file(folder, "explanations.json")

    if alert_id not in explanations:
        raise HTTPException(
            status_code=404,
            detail=f"No explanation found for alert {alert_id}."
        )

    return {
        "alert_id": alert_id,
        **explanations[alert_id]
    }


# 6. Get anomalies
@app.get("/api/anomalies")
def anomalies():
    _, folder = data_dir()

    df = read_csv_file(folder, "anomalies.csv")

    return df.fillna("").to_dict(orient="records")


# 7. Get LiDAR schedule
@app.get("/api/schedule")
def schedule():
    _, folder = data_dir()

    df = read_csv_file(folder, "schedule.csv")

    return df.fillna("").to_dict(orient="records")


# 8. Get evaluation metrics
@app.get("/api/metrics")
def metrics():
    _, folder = data_dir()

    return read_json_file(folder, "metrics.json")


# 9. Get space environment data
@app.get("/api/space_env")
def space_env():
    _, folder = data_dir()

    df = read_csv_file(folder, "space_env.csv")

    return df.fillna("").to_dict(orient="records")

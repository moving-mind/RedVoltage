from pathlib import Path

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


def data_dir():
    """Use data/out if it has objects.csv, else data/sample, else data/mock."""
    for name in ("out", "sample", "mock"):
        folder = ROOT / "data" / name
        if (folder / "objects.csv").exists():
            return name, folder
    raise HTTPException(status_code=500, detail="No objects.csv found")


@app.get("/api/health")
def health():
    name, _ = data_dir()
    return {"status": "ok", "dataset": name}


@app.get("/api/objects")
def objects(group: str | None = None):
    _, folder = data_dir()
    df = pd.read_csv(folder / "objects.csv").fillna("")
    if group:
        df = df[df["group"] == group.upper()]
    return df.to_dict(orient="records")
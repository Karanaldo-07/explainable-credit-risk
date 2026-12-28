from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from plotly.offline import get_plotlyjs

ROOT = Path(__file__).resolve().parent
app = FastAPI(title="Credit risk • Probability audit")


@app.get("/")
def home():
    return FileResponse(ROOT / "index.html")


@app.get("/plotly.js")
def plotly():
    return Response(get_plotlyjs(), media_type="application/javascript")


@app.get("/report")
def report():
    path = ROOT / "report.json"
    if not path.exists():
        raise HTTPException(503, "Run python pipeline.py")
    return FileResponse(path)


from functools import lru_cache

import joblib
from pydantic import BaseModel, Field, FiniteFloat
from threadpoolctl import threadpool_limits

from pipeline import CACHE, explain


class Account(BaseModel):
    limit: FiniteFloat = Field(gt=0)
    latest: int = Field(ge=-2, le=8)
    late_months: int = Field(ge=0, le=6)
    utilization: FiniteFloat
    mean_bill: FiniteFloat
    mean_payment: FiniteFloat = Field(ge=0)


@lru_cache
def artifact():
    path = CACHE / "credit.joblib"
    if not path.exists():
        raise HTTPException(503, "Train first")
    return joblib.load(path)


@app.post("/predict")
def predict(row: Account):
    if not int(row.latest > 0) <= row.late_months <= 5 + int(row.latest > 0):
        raise HTTPException(422, "Inconsistent delays")
    with threadpool_limits(limits=2):
        return explain(*artifact(), row.model_dump())

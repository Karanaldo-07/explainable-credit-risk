import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import CACHE, app
from pipeline import audit, features, threshold

c = TestClient(app)
example = dict(
    limit=100000,
    latest=2,
    late_months=3,
    utilization=0.5,
    mean_bill=50000,
    mean_payment=2000,
)


def test_contract():
    for x in [dict(limit=0), dict(late_months=0), dict(latest=9)]:
        assert c.post("/predict", json=example | x).status_code == 422


def test_no_demographics():
    df = pd.DataFrame(
        [
            {
                **{f"PAY_{i}": 0 for i in [0, 2, 3, 4, 5, 6]},
                **{
                    f"{name}{i}": 5
                    for i in range(1, 7)
                    for name in ["BILL_AMT", "PAY_AMT"]
                },
                "LIMIT_BAL": 10,
                "SEX": 1,
            }
        ]
    )
    x = features(df)
    assert x.equals(features(df.assign(SEX=2))) and set(x) == set(example)
    assert x.utilization.iloc[0] == 0.5


def test_rates():
    assert threshold([1, 0], np.array([0.3, 0.2]), 0.3)["recall"] == 1
    assert sum(v["n"] for v in audit([1, 0], [1.0, 0.0])) == 2


def test_reconcile():
    d = c.get("/report").json()
    assert sum(g["n"] for g in d["groups"].values()) == 6000
    assert sum(g["clients"] for g in d["sql"]) == 30000
    assert d["choice"] == min(
        d["validation"], key=lambda k: d["validation"][k]["brier"]
    )


@pytest.mark.skipif(
    not (CACHE / "credit.joblib").exists(), reason="local training required"
)
def test_score():
    z = c.post("/predict", json=example).json()
    assert 0 <= z["score"] <= 1 and set(z["change"]) == set(example)

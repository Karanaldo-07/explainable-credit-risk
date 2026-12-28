"""Audit a fixed historic cohort. All fitting and calibration happen inside training."""

import json
import logging
import zipfile
from io import BytesIO
from pathlib import Path

import duckdb
import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from source import CACHE, acquire


def read():
    with zipfile.ZipFile(acquire()) as z:
        df = pd.read_excel(BytesIO(z.read(z.namelist()[0])), header=1)
    return df.rename(columns={"default payment next month": "target"})


def features(df):
    recent = df[["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]]
    return pd.DataFrame(
        dict(
            limit=df.LIMIT_BAL,
            latest=df.PAY_0,
            late_months=recent.gt(0).sum(axis=1),
            utilization=df.BILL_AMT1 / df.LIMIT_BAL,
            mean_bill=df[[f"BILL_AMT{i}" for i in range(1, 7)]].mean(axis=1),
            mean_payment=df[[f"PAY_AMT{i}" for i in range(1, 7)]].mean(axis=1),
        )
    )


def metrics(y, p):
    return dict(
        auc=roc_auc_score(y, p),
        ap=average_precision_score(y, p),
        brier=brier_score_loss(y, p),
    )


def threshold(y, p, t):
    tn, fp, fn, tp = map(int, confusion_matrix(y, p >= t, labels=[0, 1]).ravel())
    return dict(
        cutoff=t,
        precision=tp / max(1, tp + fp),
        recall=tp / max(1, tp + fn),
        fpr=fp / max(1, fp + tn),
        f1=2 * tp / max(1, 2 * tp + fp + fn),
        flagged=tp + fp,
        misses=fn,
        n=len(y),
    )


def audit(y, p):
    table = pd.DataFrame(dict(observed=y, score=p))
    table["band"] = pd.cut(
        p,
        [-1, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1],
        labels=[f"{i * 10}–{i * 10 + 10}%" for i in range(10)],
    )
    return (
        table.groupby("band", observed=True)
        .agg(
            n=("score", "size"),
            estimated=("score", "mean"),
            actual=("observed", "mean"),
        )
        .reset_index()
        .to_dict("records")
    )


def fit(df):
    if (
        not df.ID.is_unique
        or df.isna().any().any()
        or not df.target.isin([0, 1]).all()
        or (df.LIMIT_BAL <= 0).any()
    ):
        raise ValueError("Invalid client records")
    db = duckdb.connect()
    db.register("clients", df)
    profile = db.sql(Path("analysis.sql").read_text()).df()
    train, rest = train_test_split(
        df, test_size=0.4, random_state=42, stratify=df.target
    )
    val, test = train_test_split(
        rest, test_size=0.5, random_state=42, stratify=rest.target
    )
    x, y = features(train), train.target
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    choices = {
        "Logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)),
        "Forest": RandomForestClassifier(
            n_estimators=85, min_samples_leaf=35, random_state=42
        ),
        "Boosting": HistGradientBoostingClassifier(
            max_iter=65, max_leaf_nodes=10, random_state=42, early_stopping=False
        ),
    }
    scores = {}
    for k, m in choices.items():
        logging.info("Cross-validating %s", k)
        auc = cross_val_score(m, x, y, scoring="roc_auc", cv=cv)
        scores[k] = dict(mean=auc.mean(), sd=auc.std())
    key = max(scores, key=lambda k: scores[k]["mean"])
    base = choices[key]
    models = {
        "Raw": base.fit(x, y),
        "Sigmoid": CalibratedClassifierCV(base, method="sigmoid", cv=cv).fit(x, y),
    }
    checks = {
        k: metrics(val.target, m.predict_proba(features(val))[:, 1])
        for k, m in models.items()
    }
    selected = min(checks, key=lambda k: checks[k]["brier"])
    model = models[selected]
    prob = model.predict_proba(features(test))[:, 1]
    grid = [threshold(test.target, prob, i / 100) for i in range(5, 86, 5)]
    groups = {}
    for code, description in [(1, "Male"), (2, "Female")]:
        mask = test.SEX == code
        groups[description] = dict(
            **threshold(test.target[mask], prob[mask], 0.3),
            base_rate=test.target[mask].mean(),
            **metrics(test.target[mask], prob[mask]),
        )
    joblib.dump((model, x.median()), CACHE / "credit.joblib")
    return dict(
        sql=profile.to_dict("records"),
        cv=scores,
        model=key,
        validation=checks,
        choice=selected,
        test=metrics(test.target, prob),
        grid=grid,
        groups=groups,
        bands=audit(test.target, prob),
    )


def explain(model, ref, inputs):
    probes = pd.DataFrame([inputs] * (len(ref) + 1), columns=ref.index, dtype=float)
    for i, m in enumerate(ref):
        probes.iloc[i + 1, i] = m
    p = model.predict_proba(probes)[:, 1]
    return dict(score=p[0], change=dict(zip(ref.index, p[0] - p[1:])))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    with threadpool_limits(limits=3):
        report = fit(read())
    Path("report.json").write_text(json.dumps(report, indent=2))
    print(
        {k: v for k, v in report.items() if k not in ["grid", "bands"]},
        report["grid"][5],
    )

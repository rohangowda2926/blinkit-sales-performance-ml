"""Pre-campaign revenue prediction baseline with a future-date holdout.

Run: python -m src.train --data path/to/blinkit_marketing_performance.csv
The original notebook is retained as historical exploration; this script is
the reproducible, leakage-aware experiment.
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

CATEGORICAL = ["campaign_name", "target_audience", "channel"]
NUMERIC = ["spend", "month", "day_of_week"]
FEATURES = CATEGORICAL + NUMERIC
REQUIRED = {"date", "revenue_generated", "spend", *CATEGORICAL}


def prepare_data(path: str | Path) -> pd.DataFrame:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"CSV not found: {source}")
    frame = pd.read_csv(source)
    missing = REQUIRED - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    frame = frame.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    for col in ("spend", "revenue_generated"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.dropna(subset=["date", "spend", "revenue_generated"])
    frame = frame[(frame["spend"] >= 0) & (frame["revenue_generated"] >= 0)]
    if frame.empty:
        raise ValueError("No valid nonnegative campaign rows")
    frame["month"] = frame["date"].dt.month
    frame["day_of_week"] = frame["date"].dt.dayofweek
    return frame.sort_values("date").reset_index(drop=True)


def split_future(frame: pd.DataFrame):
    dates = sorted(frame["date"].dt.normalize().unique())
    if len(dates) < 5:
        raise ValueError("At least five distinct dates are needed for a future holdout")
    cutoff = dates[int(len(dates) * 0.8)]
    train = frame[frame["date"].dt.normalize() < cutoff].copy()
    test = frame[frame["date"].dt.normalize() >= cutoff].copy()
    if train.empty or test.empty:
        raise ValueError("Time split produced an empty partition")
    return train, test


def score(y_true, prediction) -> dict:
    return {
        "mae": round(float(mean_absolute_error(y_true, prediction)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, prediction))), 4),
        "r2": round(float(r2_score(y_true, prediction)), 4),
    }


def train(path: str | Path, output: str | Path = "artifacts") -> dict:
    frame = prepare_data(path)
    train_frame, test_frame = split_future(frame)
    x_train, x_test = train_frame[FEATURES], test_frame[FEATURES]
    y_train, y_test = train_frame["revenue_generated"], test_frame["revenue_generated"]

    baseline = DummyRegressor(strategy="median").fit(x_train, y_train)
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUMERIC),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), CATEGORICAL),
    ])
    model = Pipeline([
        ("preprocess", prep),
        ("regressor", RandomForestRegressor(
            n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)),
    ])
    model.fit(x_train, y_train)
    result = {
        "dataset": Path(path).name,
        "train_rows": len(train_frame), "test_rows": len(test_frame),
        "train_through": train_frame["date"].max().date().isoformat(),
        "test_from": test_frame["date"].min().date().isoformat(),
        "features": FEATURES,
        "excluded_after_campaign": ["roas", "impressions", "clicks", "conversions"],
        "baseline_median": score(y_test, baseline.predict(x_test)),
        "random_forest": score(y_test, model.predict(x_test)),
        "interpretation": "Observational prediction only; no causal marketing ROI claim.",
    }
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    joblib.dump(model, destination / "model.joblib")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    print(json.dumps(train(args.data, args.output), indent=2))

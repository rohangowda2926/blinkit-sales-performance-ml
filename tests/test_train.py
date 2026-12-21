from datetime import date, timedelta
import json

import pandas as pd
import pytest

from src.train import FEATURES, prepare_data, split_future, train


def sample_rows():
    rows = []
    for day in range(30):
        for channel in ("App", "Email"):
            spend = 500 + day * 10
            revenue = 1000 + spend * 1.5 + (100 if channel == "App" else 0)
            rows.append({
                "date": (date(2026, 1, 1) + timedelta(days=day)).isoformat(),
                "campaign_name": "Weekend Special" if day % 2 else "New User Discount",
                "target_audience": "Regular", "channel": channel,
                "spend": spend, "revenue_generated": revenue,
                "roas": revenue / spend, "impressions": 9999,
                "clicks": 500, "conversions": 100,
            })
    return rows


def test_future_holdout_and_no_target_derived_features(tmp_path):
    source = tmp_path / "campaigns.csv"
    pd.DataFrame(sample_rows()).to_csv(source, index=False)
    prepared = prepare_data(source)
    early, late = split_future(prepared)
    assert early["date"].max() < late["date"].min()
    assert set(FEATURES).isdisjoint({"roas", "revenue_generated", "clicks", "conversions"})

    result = train(source, tmp_path / "artifacts")
    assert result["train_rows"] + result["test_rows"] == 60
    assert result["train_through"] < result["test_from"]
    assert set(result["random_forest"]) == {"mae", "rmse", "r2"}
    assert (tmp_path / "artifacts" / "model.joblib").exists()
    assert json.loads((tmp_path / "artifacts" / "metrics.json").read_text()) == result


def test_missing_columns_and_short_history(tmp_path):
    source = tmp_path / "bad.csv"
    pd.DataFrame([{"date": "2026-01-01", "spend": 10}]).to_csv(source, index=False)
    with pytest.raises(ValueError, match="Missing columns"):
        prepare_data(source)

    source = tmp_path / "short.csv"
    pd.DataFrame(sample_rows()[:4]).to_csv(source, index=False)
    with pytest.raises(ValueError, match="five distinct dates"):
        split_future(prepare_data(source))

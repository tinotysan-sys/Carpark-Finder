
import pandas as pd

from src.availability_api import (
    check_availability_freshness
)


def test_availability_status():
    now = pd.Timestamp.now(
        tz="Asia/Singapore"
    )

    df = pd.DataFrame({
        "car_park_no": ["A", "B", "C"],
        "update_datetime": [
            now - pd.Timedelta(minutes=2),
            now - pd.Timedelta(minutes=30),
            pd.NaT
        ]
    })

    result = check_availability_freshness(
        df,
        max_age_minutes=10
    )

    assert result["availability_status"].tolist() == [
        "Fresh", "Stale", "Unknown"
    ]


def test_missing_timestamp():
    df = pd.DataFrame({
        "car_park_no": ["A"],
        "update_datetime": [None]
    })

    result = check_availability_freshness(df)

    assert result.loc[0, "availability_status"] == "Unknown"

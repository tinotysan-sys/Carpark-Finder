import pandas as pd
import requests
from pathlib import Path
from pyproj import Transformer

BASE_DIR = Path(__file__).resolve().parent.parent

CARPARK_FILE = (
    BASE_DIR / "data" / "HDBCarparkInformation.csv"
)

AVAILABILITY_URL = (
    "https://api.data.gov.sg/v1/"
    "transport/carpark-availability"
)

def load_carpark_info():
    df = pd.read_csv(CARPARK_FILE)
    df["car_park_no"] = df["car_park_no"].str.strip().str.upper()

    transformer = Transformer.from_crs("EPSG:3414", "EPSG:4326", always_xy=True)
    df["longitude"], df["latitude"] = transformer.transform(df["x_coord"], df["y_coord"])

    return df


def get_availability():
    response = requests.get(AVAILABILITY_URL, timeout=20)
    response.raise_for_status()

    payload = response.json()

    records = []
    for carpark in payload["items"][0]["carpark_data"]:
        for info in carpark["carpark_info"]:
            if info["lot_type"] == "C":
                records.append({
                    "car_park_no": carpark["carpark_number"],
                    "lots_available": int(info["lots_available"]),
                    "total_lots": int(info["total_lots"]),
                    "update_datetime": carpark["update_datetime"],
                    "lot_type": info["lot_type"]
                })

    df = pd.DataFrame(records)
    if df.empty:
        raise ValueError(
            "No car availability data returned"
        )

    df["car_park_no"] = (
        df["car_park_no"].str.strip().str.upper()
    )

    return df


def load_carpark_data():
    carparks = load_carpark_info()
    availability = get_availability()

    df = pd.merge(carparks, availability, on="car_park_no", how="left", validate="one_to_one")
    return df


def check_availability_freshness(df, max_age_minutes=30):
    result = df.copy()

    # Convert timestamps into datetime objects
    result["update_datetime"] = pd.to_datetime(
        result["update_datetime"],
        errors="coerce"
    )

    # HDB API timestamps are Singapore local time
    timestamps = result["update_datetime"]

    if timestamps.dt.tz is None:
        timestamps = timestamps.dt.tz_localize(
            "Asia/Singapore"
        )
    else:
        timestamps = timestamps.dt.tz_convert(
            "Asia/Singapore"
        )

    result["update_datetime"] = timestamps

    # Current Singapore time
    now = pd.Timestamp.now(
        tz="Asia/Singapore"
    )

    # Calculate how old the data is
    result["age_minutes"] = (
        now - result["update_datetime"]
    ).dt.total_seconds() / 60

    # Categorize freshness
    result["availability_status"] = "Unknown"

    result.loc[
        result["age_minutes"].between(
            0, max_age_minutes
        ),
        "availability_status"
    ] = "Fresh"

    result.loc[
        result["age_minutes"] > max_age_minutes,
        "availability_status"
    ] = "Stale"

    return result

import pandas as pd

from src.geospatial import find_nearest_carpark


def test_nearest_carpark_order():
    df = pd.DataFrame({
        "car_park_no": ["A", "B", "C"],
        "address": ["Near", "Far", "Middle"],
        "latitude": [1.3001, 1.3200, 1.3050],
        "longitude": [103.8501, 103.8700, 103.8550],
        "short_term_parking": [
            "WHOLE DAY", "WHOLE DAY", "WHOLE DAY"
        ],
        "lots_available": [0, 100, 20]
    })

    result = find_nearest_carpark(
        df,
        dest_lat=1.3000,
        dest_lon=103.8500,
        n=3
    )

    assert result["car_park_no"].tolist() == [
        "A", "C", "B"
    ]


def test_full_carpark_is_included():
    df = pd.DataFrame({
        "car_park_no": ["A", "B"],
        "address": ["Near", "Far"],
        "latitude": [1.3001, 1.3200],
        "longitude": [103.8501, 103.8700],
        "short_term_parking": [
            "WHOLE DAY", "WHOLE DAY"
        ],
        "lots_available": [0, 50]
    })

    result = find_nearest_carpark(
        df,
        1.3000,
        103.8500,
        n=2
    )

    assert len(result) == 2
    assert "A" in result["car_park_no"].values


from datetime import datetime
from zoneinfo import ZoneInfo

from src.pricing import (
    calculate_parking_price,
    is_short_term_allowed,
    is_free_parking
)

SGT = ZoneInfo("Asia/Singapore")


def test_standard_parking():
    price = calculate_parking_price(
        carpark_no="W1",
        start_time=datetime(2026, 12, 28, 14, 0, tzinfo=SGT),
        duration_mins=60,
        free_parking="NO",
        short_term_parking="WHOLE DAY"
    )

    assert price == 1.20


def test_central_area_parking():
    price = calculate_parking_price(
        carpark_no="BBB",
        start_time=datetime(2026, 12, 28, 14, 0, tzinfo=SGT),
        duration_mins=60,
        free_parking="NO",
        short_term_parking="WHOLE DAY"
    )

    assert price == 2.40


def test_sunday_free_parking():
    price = calculate_parking_price(
        carpark_no="W1",
        start_time=datetime(2026, 12, 27, 10, 0, tzinfo=SGT),
        duration_mins=60,
        free_parking="SUN & PH FR 7AM-10.30PM",
        short_term_parking="WHOLE DAY"
    )

    assert price == 0.0


def test_no_short_term_parking():
    assert not is_short_term_allowed(
        "NO",
        datetime(2026, 12, 28, 12, 0, tzinfo=SGT)
    )


def test_restricted_short_term_hours():
    assert not is_short_term_allowed(
        "7AM-7PM",
        datetime(2026, 12, 28, 20, 0, tzinfo=SGT)
    )


def test_sunday_afternoon_free_parking():
    sunday_morning = datetime(
        2026, 12, 27, 10, 0, tzinfo=SGT
    )

    sunday_afternoon = datetime(
        2026, 12, 27, 14, 0, tzinfo=SGT
    )

    category = "SUN & PH FR 1PM-10.30PM"

    assert not is_free_parking(category, sunday_morning)
    assert is_free_parking(category, sunday_afternoon)
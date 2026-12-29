from datetime import datetime, timedelta, time
import math
from zoneinfo import ZoneInfo
import pandas as pd
import holidays
from collections import defaultdict
import numpy as np

central_area_carparks = ["ACB", "BBB", "BRB1", "CY", "DUXM", "HLM", "KAB", "KAM",
"KAS", "PRM", "SLS", "SR1", "SR2", "TPM", "UCS", "WCB"]

# car_park_no: [(start, end, days)]
# Monday = 0, Sunday = 6
carpark_with_peakhour_charges = {
    "ACB": [(10, 18, range(5)), (8, 19, (5, 6))],
    "CY": [(10, 18, range(5)), (8, 19, (5, 6))],
    "SE21": [(10, 22, range(6))],
    "SE22": [(10, 22, range(6))],
    "SE24": [(10, 22, range(7))],
    "MP14": [(8, 20, range(7))],
    "MP15": [(8, 20, range(7))],
    "MP16": [(8, 20, range(7))],
    "HG9": [(11, 20, range(5)), (9, 20, (5, 6))],
    "HG9T": [(11, 20, range(5)), (9, 20, (5, 6))],
    "HG15": [(11, 20, range(5)), (9, 20, (5, 6))],
    "HG16": [(11, 20, range(5)), (9, 20, (5, 6))]
}

def is_peak_hour(carpark_no, dt):
    schedule = carpark_with_peakhour_charges.get(carpark_no, [])
    for start, end, days in schedule:
        if dt.weekday() in days and start<= dt.hour < end:
            return True
    return False

def get_parking_rate(carpark_no, dt):
    central = carpark_no in central_area_carparks
    central_daytime = (dt.weekday() < 6 and time(7,0) <= dt.time() < time(17, 0))

    if central and central_daytime:
        rate = 1.20 / 30
    else: rate = 0.60 / 30

    if is_peak_hour(carpark_no, dt):
        rate += 0.20 / 30
    return rate

def is_night_parking(dt):
    if (dt.time() < time(7,0) 
        or dt.time() >= time(22, 30)
    ):
        return True
    else: return False

def includes_night_hours(start, end):
    curr = start
    while curr < end:
        if is_night_parking(curr):
            return True
        curr += timedelta(minutes=1)
    return False

def is_short_term_allowed(short_term_parking, dt):
    if pd.isna(short_term_parking):
        return False

    category = str(short_term_parking).strip().upper()
    current_time = dt.time()

    if category == "WHOLE DAY":
        return True

    elif category == "7AM-10.30PM":
        return time(7, 0) <= current_time < time(22, 30)

    elif category == "7AM-7PM":
        return time(7, 0) <= current_time < time(19, 0)

    elif category == "NO":
        return False

public_holidays = holidays.Singapore()
def is_free_parking(free_parking, dt):
    if pd.isna(free_parking):
        return False

    category = str(free_parking).strip().upper()
    current_time = dt.time()

    is_sunday = dt.weekday() == 6
    is_public_holiday = dt.date() in public_holidays

    if not (is_sunday or is_public_holiday):
        return False

    if category == "SUN & PH FR 7AM-10.30PM":
        return time(7, 0) <= current_time < time(22, 30)

    elif category == "SUN & PH FR 1PM-10.30PM":
        return time(13, 0) <= current_time < time(22, 30)

    elif category == "NO":
        return False

def get_parking_period(dt):
    if is_night_parking(dt):
        if dt.time() < time(7, 0):
            period_date = (dt - timedelta(days=1)).date()
        else:
            period_date = dt.date()
        return ("night", period_date)
    return ("day", dt.date())

def calculate_parking_price(carpark_no, start_time = None, duration_mins = 30,
                            free_parking = "NO", short_term_parking = "WHOLE DAY", night_parking = "YES"):
    # validate duration and inputs
    if duration_mins <= 0:
        raise ValueError("Duration must be positive")

    # set time as current time if not provided
    if start_time is None:
        start_time = datetime.now(ZoneInfo("Asia/Singapore"))
    # determine end time
    carpark_no = carpark_no.strip().upper()
    end_time = start_time + timedelta(minutes=duration_mins)
    
    period_charges = defaultdict(float)
    curr = start_time
    for i in range(duration_mins):
        # check if parking is allowed now
        if not is_short_term_allowed(short_term_parking, curr):
            return (f"Short-term parking is not allowed at {curr.hour}:{curr.minute}")
        # check if parking is free now
        if is_free_parking(free_parking, curr):
            curr += timedelta(minutes=1)
            continue

        # differentiate day and night charges
        period = get_parking_period(curr)
        rate = get_parking_rate(carpark_no, curr)
        period_charges[period] += rate
        curr += timedelta(minutes=1)

    # accumulate charges
    price = 0.0
    for (period_type, period_date), charge in period_charges.items():
        if carpark_no in carpark_with_peakhour_charges:
            price += charge
        elif period_type == "night":
            price += min(5, charge)
        else:
            cap = 20 if carpark_no in central_area_carparks else 12
            price += min(cap, charge)

    return round(price, 2)

def format_price(price):
    if isinstance(price, str):
        return price
    if price is None or pd.isna(price):
        return "Price unavailable"
    if price == 0.0:
        return "Free parking"
    return f"${price:.2f}"

def add_prices(nearby_df, start_time = None, duration_mins = 30):
    if start_time is None:
        start_time = datetime.now(ZoneInfo("Asia/Singapore"))
    res = nearby_df.copy()
    for i, row in res.iterrows():
        price = calculate_parking_price(row["car_park_no"], start_time, duration_mins,
                                        row["free_parking"], row["short_term_parking"], row["night_parking"])
        res.at[i, "price_value"] = np.nan if isinstance(price, str) else price
        res.at[i, "price"] = format_price(price)
    return res

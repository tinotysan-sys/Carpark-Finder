import numpy as np
import time
from datetime import datetime, timedelta

def find_nearest_carpark(df, dest_lat, dest_lon, n=5):
    lat1 = np.radians(dest_lat)
    lon1 = np.radians(dest_lon)
    lat2 = np.radians(df["latitude"])
    lon2 = np.radians(df["longitude"])
    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    a = np.clip(a, 0, 1)

    d = 2 * 6371 * np.arcsin(np.sqrt(a))

    result = df.copy()
    result["distance_m"] = d * 1000
    result = result[result["short_term_parking"].str.upper() != "NO"]

    return result.nsmallest(n, "distance_m")

import requests
import streamlit as st

NOMINATIM_URL = (
    "https://nominatim.openstreetmap.org/search"
)

@st.cache_data(ttl=86400, show_spinner=False)
def search_poi(query):
    query = query.strip()

    if not query:
        return []

    headers = {
        "User-Agent": (
            "SGParkingFinder/1.0 "
            "(contact: tinoty.san@gmail.com)"
        )
    }

    params = {
        "q": f"{query}, Singapore",
        "format": "jsonv2",
        "addressdetails": 1,
        "countrycodes": "sg",
        "limit": 5
    }

    response = requests.get(
        NOMINATIM_URL,
        params=params,
        headers=headers,
        timeout=15
    )

    response.raise_for_status()

    results = []

    for place in response.json():
        address = place.get("address", {})

        results.append({
            "name": (
                place.get("name")
                or place["display_name"].split(",")[0]
            ),
            "address": place["display_name"],
            "postal_code": address.get("postcode", ""),
            "latitude": float(place["lat"]),
            "longitude": float(place["lon"]),
            "source": "OpenStreetMap"
        })

    return results

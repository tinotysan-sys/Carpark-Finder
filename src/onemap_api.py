
import os
import requests
import time
from dotenv import load_dotenv

load_dotenv()

ONEMAP_AUTH_URL = "https://www.onemap.gov.sg/api/auth/post/getToken"

_cached_token = None
_token_expiry = 0

def get_access_token(force_refresh=False):
    global _cached_token, _token_expiry

    # Reuse token if it has not expired
    if (
        not force_refresh
        and _cached_token
        and time.time() < _token_expiry - 300
    ):
        return _cached_token

    email = os.getenv("ONEMAP_EMAIL")
    password = os.getenv("ONEMAP_PW")

    if not email or not password:
        raise ValueError(
            "OneMap credentials missing from .env"
        )

    response = requests.post(
        ONEMAP_AUTH_URL,
        json={
            "email": email,
            "password": password
        },
        timeout=20
    )

    response.raise_for_status()
    data = response.json()

    token = data.get("access_token")
    expiry = data.get("expiry_timestamp")

    if not token or not expiry:
        raise ValueError(
            "Unexpected OneMap authentication response"
        )

    _cached_token = token
    _token_expiry = int(expiry)

    return _cached_token

def search_destination(query):
    url = (
        "https://www.onemap.gov.sg/"
        "api/common/elastic/search"
    )

    params = {
        "searchVal": query,
        "returnGeom": "Y",
        "getAddrDetails": "Y",
        "pageNum": 1
    }

    def make_request(token):
        return requests.get(
            url,
            headers={
                "Authorization": token
            },
            params=params,
            timeout=20
        )

    token = get_access_token()
    response = make_request(token)

    # Refresh token and retry once
    if response.status_code == 401:
        token = get_access_token(
            force_refresh=True
        )
        response = make_request(token)

    response.raise_for_status()

    return response.json()


def get_destination_suggestions(query):
    data = search_destination(query)

    suggestions = []

    for location in data.get("results", []):
        suggestions.append({
            "name": location.get("SEARCHVAL", ""),
            "address": location.get("ADDRESS", ""),
            "postal_code": location.get("POSTAL", ""),
            "latitude": float(location["LATITUDE"]),
            "longitude": float(location["LONGITUDE"])
        })

    return suggestions


def get_destination_coordinates(query):
    data = search_destination(query)

    if not data.get("results"):
        raise ValueError("Destination not found")

    location = data["results"][0]

    return (
        float(location["LATITUDE"]),
        float(location["LONGITUDE"])
    )

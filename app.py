
import streamlit as st
import pandas as pd
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from src.availability_api import load_carpark_data, check_availability_freshness
from src.onemap_api import get_destination_suggestions
from src.poi_api import search_poi
from src.geospatial import find_nearest_carpark
from src.pricing import add_prices
from src.forecasting import predict_nearby
from src.hybrid_forecasting import predict_hybrid

from streamlit_folium import st_folium
from src.map_utils import create_parking_map


# --------------------------------------------
# OneMap destination matching
# --------------------------------------------

def find_exact_match(query, suggestions):
    query = query.strip().casefold()

    for place in suggestions:
        name = place["name"].strip().casefold()
        address = place["address"].strip().casefold()

        if query == name or query == address:
            return place

        # Match exact 6-digit Singapore postal codes
        if query.isdigit() and len(query) == 6:
            postal_code = str(
                place.get("postal_code", "")
            ).strip()

            if query == postal_code:
                return place

    return None

def search_destination_combined(query):
    query = query.strip()

    if not query:
        return []

    # Search OneMap first
    onemap_results = get_destination_suggestions(query)

    if onemap_results:
        return onemap_results

    # Fallback to OpenStreetMap POI search
    return search_poi(query)

# --------------------------------------------
# Page configuration
# --------------------------------------------

st.set_page_config(
    page_title="SG Parking Finder",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 SG Parking Finder")
st.write(
    "Find nearby HDB carparks with live availability "
    "and estimated parking costs."
)


# --------------------------------------------
# Load HDB data
# --------------------------------------------

@st.cache_data(ttl=60)
def get_carpark_data():
    return load_carpark_data()


# --------------------------------------------
# Search parking function
# --------------------------------------------

def find_parking(place, n, duration, start_time):
    lat = place["latitude"]
    lon = place["longitude"]

    carpark_data = get_carpark_data()

    # Recalculate freshness after retrieving cache
    carpark_data = check_availability_freshness(
        carpark_data,
        max_age_minutes=30
    )

    # Nearest carparks regardless of availability
    nearby = find_nearest_carpark(
        carpark_data,
        lat,
        lon,
        n=n
    )

    result = add_prices(
        nearby,
        start_time=start_time,
        duration_mins=duration
    )

    result = predict_hybrid(result, target_time=start_time)

    return result, lat, lon


# --------------------------------------------
# Session state
# --------------------------------------------

if "suggestions" not in st.session_state:
    st.session_state.suggestions = []

if "searched_query" not in st.session_state:
    st.session_state.searched_query = None

if "selected_place" not in st.session_state:
    st.session_state.selected_place = None

if "parking_result" not in st.session_state:
    st.session_state.parking_result = None


# --------------------------------------------
# User inputs
# --------------------------------------------

destination = st.text_input(
    "Enter your destination",
    placeholder="e.g. Bishan MRT or 579827"
)

col1, col2 = st.columns(2)

with col1:
    duration = st.selectbox(
        "Parking duration",
        [30, 60, 90, 120, 180, 240],
        format_func=lambda x: f"{x} minutes"
    )

with col2:
    n = st.selectbox(
        "Number of nearby carparks",
        [5, 10, 15, 20]
    )

SGT = ZoneInfo("Asia/Singapore")

st.caption("Default start time is the current time")
custom_start = st.checkbox(
    "Choose a different parking start time",
    value=False
)

if custom_start:
    col1, col2 = st.columns(2)

    with col1:
        parking_date = st.date_input(
            "Parking date",
            value=datetime.now(SGT).date()
        )

    with col2:
        parking_time = st.time_input(
            "Parking start time",
            value=datetime.now(SGT).time().replace(
                second=0,
                microsecond=0
            ),
            step=60
        )

    st.caption("Note: Map only displays availability in the current time. "
               "Custom start time only calculates estimated price")


# --------------------------------------------
# Calculate parking start time
# --------------------------------------------

def get_start_time():
    if custom_start:
        return datetime.combine(
            parking_date,
            parking_time,
            tzinfo=SGT
        )

    return datetime.now(SGT)


# --------------------------------------------
# Execute parking search
# --------------------------------------------

def execute_parking_search(place):
    start_time = get_start_time()

    result, lat, lon = find_parking(
        place,
        n=n,
        duration=duration,
        start_time=start_time
    )

    st.session_state.parking_result = {
        "result": result,
        "lat": lat,
        "lon": lon,
        "start_time": start_time,
        "duration": duration,
        "place": place
    }


# --------------------------------------------
# Find Parking button
# --------------------------------------------

if st.button("Find Parking", type="primary"):

    # Clear previous search
    st.session_state.parking_result = None
    st.session_state.selected_place = None
    st.session_state.suggestions = []

    query = destination.strip()

    if not query:
        st.warning("Please enter a destination.")

    else:
        try:
            with st.spinner("Searching destination..."):
                suggestions = search_destination_combined(query)

            st.session_state.suggestions = suggestions
            st.session_state.searched_query = query

            exact_match = find_exact_match(
                query,
                suggestions
            )

            if exact_match is not None:
                st.session_state.selected_place = exact_match

                with st.spinner("Finding nearby carparks..."):
                    execute_parking_search(exact_match)

            elif len(suggestions) == 1:
                # One possible result
                place = suggestions[0]
                st.session_state.selected_place = place

                with st.spinner("Finding nearby carparks..."):
                    execute_parking_search(place)

            elif not suggestions:
                st.warning(
                    "No matching destination found. "
                    "Try a more specific address or postal code."
                )

            # Multiple ambiguous results:
            # dropdown appears below

        except Exception as e:
            st.error(
                "Unable to retrieve parking information. "
                "Please try again."
            )
            # Uncomment for local debugging:
            # st.exception(e)


# --------------------------------------------
# Handle ambiguous destinations
# --------------------------------------------

query_matches = (
    destination.strip()
    == st.session_state.searched_query
)

if (
    query_matches
    and st.session_state.suggestions
    and st.session_state.selected_place is None
):

    st.info(
        "Multiple locations found. "
        "Please select the correct destination."
    )

    selected = st.selectbox(
        "Choose your destination",
        st.session_state.suggestions,
        index=None,
        placeholder="Select a location",
        format_func=lambda place: (
            f"{place['name']} — {place['address']}"
        )
    )

    if st.button(
        "Confirm Destination",
        disabled=selected is None
    ):
        try:
            st.session_state.selected_place = selected

            with st.spinner("Finding nearby carparks..."):
                execute_parking_search(selected)

            st.rerun()

        except Exception as e:
            st.error("Unable to retrieve parking information.")
            # st.exception(e)


# --------------------------------------------
# Display parking results
# --------------------------------------------

parking_data = st.session_state.parking_result

# Don't display old results if search text changed
if (
    parking_data is not None
    and destination.strip()
    == st.session_state.searched_query
):

    result = parking_data["result"]
    lat = parking_data["lat"]
    lon = parking_data["lon"]
    start_time = parking_data["start_time"]
    duration_used = parking_data["duration"]

    if result.empty:
        st.info("No nearby HDB carparks found.")

    else:
        end_time = start_time + timedelta(
            minutes=duration_used
        )

        if (start_time - datetime.now(SGT)).total_seconds() / 60 >= 7.5:
            show_predictions = True
        else:
            show_predictions = False

        st.info(
            f"Parking period: "
            f"{start_time:%d %b %Y, %I:%M %p} "
            f"to {end_time:%d %b %Y, %I:%M %p} (SGT)"
        )

        # Prepare display table
        display = result.copy()

        display["Availability"] = display.apply(
            lambda row: (
                str(int(row["lots_available"]))
                if row["availability_status"] != "Unknown"
                and pd.notna(row["lots_available"])
                else "Unknown"
            ),
            axis=1
        )

        display["Predicted availability"] = (
            result["predicted_lots"].apply(
                lambda value: (
                    f"{int(value)} lots"
                    if pd.notna(value)
                    else "Unavailable"
                )
            )
        )

        display["Last updated"] = (
            display["age_minutes"].apply(
                lambda age: (
                    f"{int(age)} mins ago"
                    if pd.notna(age) and age >= 0
                    else "Unknown"
                )
            )
        )

        display["Distance (m)"] = (
            display["distance_m"].round(0)
        )

        display = display.rename(
            columns={
                "address": "Carpark",
                "price": "Estimated price",
                "availability_status": "Status"
            }
        )

        # Map
        st.subheader("Nearby Carparks")

        parking_map = create_parking_map(
            result,
            dest_lat=lat,
            dest_lon=lon,
            show_predictions=show_predictions
        )

        st_folium(
            parking_map,
            height=500,
            use_container_width=True,
            returned_objects=[]
        )

        st.caption(
            "🟢 30%+ available | "
            "🟠 10–30% available | "
            "🔴 Below 10% available | "
            "⚪ Unknown | "
            "❗ Outdated availability"
        )

        # Results table
        if show_predictions:
            st.dataframe(
                display[
                    [
                        "Carpark",
                        "Distance (m)",
                        "Predicted availability",
                        "Estimated price"
                    ]
                ],
                hide_index=True,
                use_container_width=True
            )
            st.caption("Predicted availability value is a rough estimation "
                       "of the availability of parking at a location at a future time, "
                       "it is not the actual value")
        else:
            st.dataframe(
                display[
                    [
                       "Carpark",
                        "Distance (m)",
                        "Availability",
                        "Status",
                        "Last updated",
                        "Estimated price"
                    ]
                ],
            hide_index=True,
            use_container_width=True
        )

        # Freshness warning
        unreliable_count = (
            result["availability_status"] != "Fresh"
        ).sum()

        if unreliable_count > 0:
            st.warning(
                f"{unreliable_count} of the displayed "
                "carparks have outdated or missing "
                "availability data. Their current "
                "availability cannot be confirmed."
            )

        st.caption(
            "Availability reflects the latest HDB data "
            "and may change before arrival. Distances "
            "are straight-line estimates."
        )
        st.caption(
            "Parking prices are estimates based on "
            "[HDB's official short-term parking charges]"
            "(https://www.hdb.gov.sg/parking/other-parking-matters/shortterm-parking/shortterm-parking-charges). "
            "Actual charges may vary."
        )


st.divider()

with st.expander("Data Sources & Attribution"):

    st.markdown("""
    SG Parking Finder uses the following data sources:

    - [HDB Carpark Availability](
    https://data.gov.sg/datasets/d_ca933a644e55d34fe21f28b8052fac63/view
    ) — Live parking availability.

    - [HDB Carpark Information](
    https://data.gov.sg/datasets/d_23f946fa557947f93a8043bbef41dd09/view
    ) — Carpark locations and details.

    - [OneMap API](
    https://www.onemap.gov.sg/apidocs/
    ) — Destination search.

    - [HDB Short-Term Parking Charges](
    https://www.hdb.gov.sg/parking/other-parking-matters/shortterm-parking/shortterm-parking-charges
    ) — Parking rate reference.

    - [OpenStreetMap](
    https://www.openstreetmap.org/copyright
    ) — Map data.

    **Disclaimer:** Parking availability and prices
    are estimates based on available information.
    Actual conditions and charges may differ.

    This is an independent project and is not
    affiliated with or endorsed by the Singapore
    Government.
    """)


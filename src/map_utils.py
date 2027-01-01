
import folium
import pandas as pd
from folium import DivIcon
from urllib.parse import urlencode
from html import escape


def create_parking_map(df, dest_lat, dest_lon, show_predictions=False):
    # Create map centered on destination
    m = folium.Map(
        location=[dest_lat, dest_lon],
        zoom_start=15,
        tiles="OpenStreetMap",
        control_scale=True
    )

    # Destination marker
    folium.Marker(
        location=[dest_lat, dest_lon],
        tooltip="Your destination",
        popup="Your destination",
        icon=folium.Icon(
            color="blue",
            icon="flag"
        )
    ).add_to(m)

    # Carpark markers
    for _, row in df.iterrows():
        if pd.isna(row["latitude"]) or pd.isna(row["longitude"]):
            continue

        status = row.get("availability_status", "Unknown")
        lots = row["lots_available"]
        total = row["total_lots"]
        predicted = row["predicted_lots"]

        has_prediction = pd.notna(predicted) and show_predictions

        if status == "Unknown":
            color = "#64748B"
            label = "?"

        else:
            ratio = (
                lots / total if pd.notna(lots) and pd.notna(total) and total > 0 else None
            )
            if status == "Stale":
                label = "❗"
            else:
                label = str(int(lots) if ratio != None else "?")

            if ratio is None:
                color = "#64748B"
            elif ratio >= 0.30:
                color = "#16A34A"
            elif ratio >= 0.10:
                color = "#F59E0B"
            else:
                color = "#DC2626"

        google_maps_url = ("https://www.google.com/maps/dir/?" + urlencode({"api": "1",
                                                                            "destination": f"{row["latitude"]},{row["longitude"]}",
                                                                            "travelmode": "driving"})
                                                                            )
        
        if status == "Fresh" and pd.notna(lots):
            current_text = f"{int(lots)} lots"
        elif status == "Stale":
            current_text = f"{int(lots)} lots (Availability outdated)"
        else:
            current_text = "Availability unknown"

        address = escape(str(row["address"]))
        price = escape(str(row["price"]))

        if has_prediction:
            predicted_text = f"{int(predicted)} lots"
            availability_html = f"""
                <p>
                    Currently available:
                    <b>{current_text}</b>
                </p>
                <p>
                    Predicted:
                    <b>{predicted_text}</b>
                </p>
            """
        else:
            availability_html = f"""
                <p>
                    Available lots:
                    <b>{current_text}</b>
                </p>
            """

        popup_html = f"""
        <div style="min-width:180px">
            <b>{address}</b>
            {availability_html}
            <p>Distance: {row['distance_m']:.0f} m</p>
            <p>Estimated price: {price}</p>
            <a
            href="{google_maps_url}"
            target="_blank"
            rel="noopener noreferrer"
            style="
                display:block;
                background:#2563EB;
                color:white;
                padding:10px;
                border-radius:7px;
                text-align:center;
                text-decoration:none;
                font-weight:bold;
                margin-top:12px;"
            >
               Navigate with Google Maps ↗
            </a>
        </div>
        """

        marker_html = f"""
        <div style="
            background:{color};
            color:white;
            border:2px solid white;
            border-radius:10px;
            padding:5px 9px;
            font-weight:700;
            font-size:13px;
            text-align:center;
            box-shadow:0 2px 6px #0003;
            white-space:nowrap;
        ">{label}</div>
        """

        folium.Marker(
            location=[row["latitude"], row["longitude"]],
            tooltip=str(row["address"]),
            popup=folium.Popup(
                popup_html,
                max_width=260
            ),
            icon=DivIcon(
                html=marker_html,
                icon_size=(40, 30),
                icon_anchor=(20, 15)
            )
        ).add_to(m)

    # Automatically fit all markers
    coordinates = [
        [dest_lat, dest_lon]
    ]

    coordinates += (
        df[["latitude", "longitude"]]
        .dropna()
        .values.tolist()
    )

    if len(coordinates) > 1:
        m.fit_bounds(coordinates, padding=(35, 35))

    return m

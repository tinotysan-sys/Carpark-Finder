# 🚗 SG Parking Finder
A real-time HDB parking availability and price estimation web application for Singapore, built using Python, Streamlit, and government open data APIs.

### 🌐 Live Demo
**[Try SG Parking Finder](https://carpark-finder-en3uqxbjvbzpxzda5hgdav.streamlit.app)**

SG Parking Finder helps drivers discover nearby HDB carparks, compare available parking lots, estimate parking costs, and navigate to their preferred carpark. This programme uses data from Housing and Development Board, Singapore from data.gov.sg, including carpark availability API and dataset on carpark information.


## Features
### Destination seaerch
- Search for destinations using building names, addresses, or Singapore postal codes.
- Uses the OneMap API to convert destinations into geographical coordinates.
- Automatically selects an unambiguous exact match and offers location suggestions when multiple destinations match.
### Nearby carpark finder
- Finds the nearest HDB carparks using the Haversine formula to calculate straight-line distance between each carpark and the selected destination.
- Displays the closest carparks to destination.
### Live parking availability
- Retrieves the latest available parking lots from Singapore's HDB Carpark Availability API.
- Displays the number of available parking lots and the last reported update time.
- Detects stale or missing availability data and warns users when availability cannot be confirmed.
- Uses availability-based map marker colours to help users compare carparks.
### Predicted parking availability
- Uses historical average and machine learning to predict availability at a carpark at a future time
- Predicts availability using current availability, historical lag features, temporal patterns, and carpark characteristics.
### Interactive parking map
- Displays nearby carparks using Folium and OpenStreetMap.
- Uses coloured markers to represent reported parking availability.
- Shows carpark details, available lots, distance, and estimated parking price in clickable popups.
- Provides Google Maps driving directions links for each carpark.


## Data Sources
This project uses publicly accessible Singapore government datasets and APIs.

| Data source | Purpose |
|------------|---------|
| [HDB Carpark Availability](https://data.gov.sg/datasets/d_ca933a644e55d34fe21f28b8052fac63/view) | Latest reported parking lot availability |
| [HDB Carpark Information](https://data.gov.sg/datasets/d_23f946fa557947f93a8043bbef41dd09/view) | Carpark locations, identifiers, parking types, and operating information |
| [OneMap API](https://www.onemap.gov.sg/apidocs/) | Destination search and geographical coordinates |
| [HDB Short-Term Parking Charges](https://www.hdb.gov.sg/parking/other-parking-matters/shortterm-parking/shortterm-parking-charges) | Official HDB parking rate reference |
| [OpenStreetMap](https://www.openstreetmap.org/copyright) | Map data and attribution |
| [OpenStreetMap / Nominatim](https://www.openstreetmap.org/copyright) | Place-name search and location information. |

HDB datasets are provided under the [Singapore Open Data Licence](https://data.gov.sg/open-data-licence). 
This project is independent and is not affiliated with or endorsed by HDB, OneMap, or the Singapore Government.


## Data Attribution and Disclaimer

This application uses data from Singapore government sources, including the Housing & Development Board and OneMap. Government datasets are subject to their respective licensing terms, including the Singapore Open Data Licence. Parking availability and pricing information are provided for informational purposes only. Users should verify applicable parking restrictions and charges at the carpark. 

## License 
Application source code: License to be determined. 

Third-party datasets, APIs, map tiles, and other external resources remain subject to their respective terms and licences.


import sqlite3
import time
import logging
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# ==================================================
# CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "parking_history.db"

API_URL = (
    "https://api.data.gov.sg/v1/"
    "transport/carpark-availability"
)

START = "2026-11-02 00:00:00"
END = "2026-12-27 23:45:00"

INTERVAL = "15min"
REQUEST_DELAY = 1.0
MAX_SOURCE_AGE_MINUTES = 30

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


# ==================================================
# DATABASE
# ==================================================

def initialize_database():
    DB_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with sqlite3.connect(DB_PATH) as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS
            availability_history (
                car_park_no TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                lots_available INTEGER NOT NULL,
                total_lots INTEGER NOT NULL,
                PRIMARY KEY (car_park_no, timestamp)
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS
            completed_requests (
                requested_time TEXT PRIMARY KEY,
                completed_at TEXT NOT NULL,
                record_count INTEGER NOT NULL
            )
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_carpark_timestamp
            ON availability_history (
                car_park_no, timestamp
            )
        """)


def get_completed_requests():
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            "SELECT requested_time FROM completed_requests"
        ).fetchall()

    return {row[0] for row in rows}


# ==================================================
# API SESSION WITH RETRIES
# ==================================================

def create_session():
    retry_strategy = Retry(
        total=4,
        connect=4,
        read=4,
        backoff_factor=2,
        status_forcelist=[
            429, 500, 502, 503, 504
        ],
        allowed_methods=["GET"],
        respect_retry_after_header=True
    )

    adapter = HTTPAdapter(
        max_retries=retry_strategy
    )

    session = requests.Session()
    session.mount("https://", adapter)

    return session


# ==================================================
# TIMESTAMP HELPERS
# ==================================================

def to_sgt(value):
    """
    Convert a timestamp to Singapore time.

    Naive timestamps are interpreted as SGT.
    """
    dt = pd.Timestamp(value)

    if pd.isna(dt):
        return pd.NaT

    if dt.tzinfo is None:
        return dt.tz_localize("Asia/Singapore")

    return dt.tz_convert("Asia/Singapore")


def timestamp_key(value):
    return to_sgt(value).isoformat()


# ==================================================
# FETCH HISTORICAL AVAILABILITY
# ==================================================

def fetch_historical_availability(dt, session):
    dt = to_sgt(dt)

    response = session.get(
        API_URL,
        params={
            "date_time": dt.strftime(
                "%Y-%m-%dT%H:%M:%S"
            )
        },
        timeout=(10, 60)
    )

    response.raise_for_status()

    return response.json()


# ==================================================
# NORMALIZE API RESPONSE
# ==================================================

def normalize_availability(payload, requested_time):
    records = []

    requested_time = to_sgt(requested_time)

    for item in payload.get("items", []):
        snapshot_time = item.get("timestamp")

        for carpark in item.get("carpark_data", []):
            carpark_id = carpark.get("carpark_number")

            source_time = carpark.get(
                "update_datetime"
            ) or snapshot_time

            if not carpark_id or not source_time:
                continue

            try:
                source_time = to_sgt(source_time)
            except (ValueError, TypeError):
                continue

            if pd.isna(source_time):
                continue

            # Reject observations from the future
            # relative to the requested historical time.
            age_minutes = (
                requested_time - source_time
            ).total_seconds() / 60

            if not (
                0 <= age_minutes <= MAX_SOURCE_AGE_MINUTES
            ):
                continue

            for info in carpark.get("carpark_info", []):

                if info.get("lot_type") != "C":
                    continue

                try:
                    available = int(
                        info["lots_available"]
                    )
                    total = int(info["total_lots"])
                except (ValueError, TypeError, KeyError):
                    continue

                if not (
                    total > 0
                    and 0 <= available <= total
                ):
                    continue

                records.append({
                    "car_park_no": str(
                        carpark_id
                    ).strip().upper(),
                    "timestamp": source_time.isoformat(),
                    "lots_available": available,
                    "total_lots": total
                })

    if not records:
        return pd.DataFrame(columns=[
            "car_park_no",
            "timestamp",
            "lots_available",
            "total_lots"
        ])

    df = pd.DataFrame(records)

    # Ensure one record per carpark/update time
    df = df.drop_duplicates(
        subset=["car_park_no", "timestamp"],
        keep="last"
    )

    return df


# ==================================================
# SAVE DATA TO SQLITE
# ==================================================

def save_snapshot(df, requested_time):
    if df.empty:
        return 0

    request_key = timestamp_key(requested_time)

    rows = list(
        df[
            [
                "car_park_no",
                "timestamp",
                "lots_available",
                "total_lots"
            ]
        ].itertuples(index=False, name=None)
    )

    completed_at = pd.Timestamp.now(
        tz="Asia/Singapore"
    ).isoformat()

    with sqlite3.connect(DB_PATH) as conn:

        # Atomic transaction:
        # records and checkpoint commit together.
        conn.executemany(
            """
            INSERT OR IGNORE INTO availability_history
            (
                car_park_no,
                timestamp,
                lots_available,
                total_lots
            )
            VALUES (?, ?, ?, ?)
            """,
            rows
        )

        conn.execute(
            """
            INSERT INTO completed_requests
            (
                requested_time,
                completed_at,
                record_count
            )
            VALUES (?, ?, ?)
            ON CONFLICT(requested_time)
            DO UPDATE SET
                completed_at = excluded.completed_at,
                record_count = excluded.record_count
            """,
            (
                request_key,
                completed_at,
                len(rows)
            )
        )

    return len(rows)


# ==================================================
# BACKFILL HISTORICAL DATA
# ==================================================

def backfill_history():
    initialize_database()

    timestamps = pd.date_range(
        start=START,
        end=END,
        freq=INTERVAL,
        tz="Asia/Singapore"
    )

    completed = get_completed_requests()

    logger.info(
        "Total requested snapshots: %s",
        len(timestamps)
    )

    logger.info(
        "Previously completed: %s",
        len(completed)
    )

    successful = 0
    failed = []

    with create_session() as session:

        for i, dt in enumerate(timestamps, start=1):
            key = timestamp_key(dt)

            if key in completed:
                continue

            try:
                payload = fetch_historical_availability(
                    dt, session
                )

                frame = normalize_availability(
                    payload, dt
                )

                if frame.empty:
                    logger.warning(
                        "No valid records for %s", key
                    )
                    failed.append(key)
                    continue

                saved = save_snapshot(frame, dt)

                completed.add(key)
                successful += 1

                if successful % 25 == 0:
                    logger.info(
                        "Progress: %s/%s | "
                        "New successful: %s | "
                        "Last snapshot rows: %s",
                        i,
                        len(timestamps),
                        successful,
                        saved
                    )

            except (
                requests.RequestException,
                ValueError,
                sqlite3.Error
            ) as e:
                logger.error(
                    "Failed at %s: %s",
                    key, e
                )
                failed.append(key)

            finally:
                time.sleep(REQUEST_DELAY)

    logger.info("Backfill finished.")
    logger.info(
        "New successful requests: %s", successful
    )
    logger.info(
        "Failed requests: %s", len(failed)
    )

    if failed:
        failure_path = (
            BASE_DIR / "data" / "failed_requests.txt"
        )

        failure_path.write_text(
            "\n".join(failed) + "\n",
            encoding="utf-8"
        )

        logger.info(
            "Failed timestamps saved to %s",
            failure_path
        )


# ==================================================
# DATABASE SUMMARY
# ==================================================

def show_database_summary():
    with sqlite3.connect(DB_PATH) as conn:

        summary = pd.read_sql_query(
            """
            SELECT
                COUNT(*) AS total_records,
                COUNT(DISTINCT car_park_no)
                    AS unique_carparks,
                MIN(timestamp) AS earliest,
                MAX(timestamp) AS latest
            FROM availability_history
            """,
            conn
        )

        completed_count = conn.execute(
            """
            SELECT COUNT(*)
            FROM completed_requests
            """
        ).fetchone()[0]

    print("\nDatabase Summary")
    print(summary.to_string(index=False))
    print("Completed requests:", completed_count)


# ==================================================
# MAIN
# ==================================================

if __name__ == "__main__":
    backfill_history()
    show_database_summary()

import requests
import pandas as pd
import time
import os

# ==============================
# CONFIG
# ==============================

CENTER_LAT = 18.5204
CENTER_LON = 73.8567
OFFSETS = [-0.2, -0.1, 0, 0.1, 0.2]

YEARS = [
    ("2023-01-01", "2023-12-31"),
    ("2024-01-01", "2024-12-31"),
    ("2025-01-01", "2025-12-31")
]

# ==============================
# GRID GENERATION
# ==============================

def generate_grid():
    return [
        (round(CENTER_LAT + lat, 4), round(CENTER_LON + lon, 4))
        for lat in OFFSETS for lon in OFFSETS
    ]

# ==============================
# SAFE API CALL
# ==============================

def safe_request(url, params, sleep_time=60):
    while True:
        try:
            response = requests.get(url, params=params)

            if response.status_code == 200:
                data = response.json()
                if "hourly" in data:
                    return pd.DataFrame(data["hourly"])
                else:
                    print("⚠️ Missing hourly:", data)
                    return None

            elif response.status_code == 429:
                print("⏳ Rate limit hit. Waiting...")
                time.sleep(sleep_time)

            else:
                print(f"❌ Error {response.status_code}")
                return None

        except Exception as e:
            print("❌ Exception:", e)
            time.sleep(10)

# ==============================
# MAIN FUNCTION
# ==============================

def fetch_pune_data(output_path="aqi_pune/data/raw/pune.csv", resume=True):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    grid_points = generate_grid()

    if resume and os.path.exists(output_path):
        final_df = pd.read_csv(output_path)
        completed = set(zip(final_df["lat"], final_df["lon"]))
        print(f"🔁 Resuming: {len(completed)} locations done")
    else:
        final_df = pd.DataFrame()
        completed = set()

    for i, (lat, lon) in enumerate(grid_points):

        if (lat, lon) in completed:
            print(f"⏭️ Skipping ({lat},{lon})")
            continue

        print(f"\n📍 Processing {i+1}/25 → ({lat}, {lon})")

        location_data = []

        for start_date, end_date in YEARS:
            print(f"  📅 {start_date} → {end_date}")

            # AIR QUALITY
            aq_df = safe_request(
                "https://air-quality-api.open-meteo.com/v1/air-quality",
                {
                    "latitude": lat,
                    "longitude": lon,
                    "start_date": start_date,
                    "end_date": end_date,
                    "hourly": [
                        "pm2_5", "pm10", "nitrogen_dioxide",
                        "carbon_monoxide", "ozone"
                    ]
                }
            )

            if aq_df is None:
                continue

            # WEATHER
            weather_df = safe_request(
                "https://archive-api.open-meteo.com/v1/archive",
                {
                    "latitude": lat,
                    "longitude": lon,
                    "start_date": start_date,
                    "end_date": end_date,
                    "hourly": [
                        "temperature_2m",
                        "relative_humidity_2m",
                        "wind_speed_10m",
                        "wind_direction_10m",
                        "surface_pressure"
                    ]
                }
            )

            if weather_df is None:
                continue

            merged = pd.merge(aq_df, weather_df, on="time")
            location_data.append(merged)

            time.sleep(2)

        if location_data:
            loc_df = pd.concat(location_data, ignore_index=True)
            loc_df["lat"] = lat
            loc_df["lon"] = lon

            final_df = pd.concat([final_df, loc_df], ignore_index=True)
            final_df.to_csv(output_path, index=False)

            print(f"✅ Saved ({lat},{lon})")

    # FINAL CLEANING
    final_df["time"] = pd.to_datetime(final_df["time"])
    final_df = final_df.sort_values(["time", "lat", "lon"])
    final_df = final_df.ffill().bfill()

    final_df.to_csv(output_path, index=False)

    print("\n🎉 DATA COLLECTION COMPLETE")
    print("Shape:", final_df.shape)

    return final_df
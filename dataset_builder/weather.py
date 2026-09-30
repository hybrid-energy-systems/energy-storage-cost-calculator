"""
Step 1 - Fetch hourly irradiance and temperature for each site.

Source: Open-Meteo ERA5 reanalysis archive (archive-api.open-meteo.com).
  - ERA5 / ERA5-Land, ~25-30 km grid, hourly, 1940-present
  - No API key, CC-BY-4.0, rate-limited but generous
  - Returns GHI (shortwave_radiation), DNI, DHI (diffuse_radiation),
    2 m air temperature and 10 m wind speed

Why a reanalysis instead of metered generation:
  * it is the SAME method for German and US sites, so the four plants are
    directly comparable rather than reflecting four different TSO/ISO
    metering conventions;
  * it isolates weather from fleet growth (metered aggregate output conflates
    the two, which is what breaks year-based extrapolation);
  * it works for a plant that is not yet operating (Cider Solar Farm).

Responses are cached under dataset_builder/.cache/ so re-runs are free.
"""

import pandas as pd

from .common import cache_read, cache_write, http_get, utc_to_local_standard

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

HOURLY_VARS = [
    "shortwave_radiation",          # GHI, W/m2
    "direct_normal_irradiance",     # DNI, W/m2
    "diffuse_radiation",            # DHI, W/m2
    "temperature_2m",               # degC
    "wind_speed_10m",               # km/h
]


def _fetch_block(lat, lon, start, end):
    """Fetches one date block as a DataFrame indexed by naive UTC timestamps."""
    r = http_get(
        ARCHIVE_URL,
        params={
            "latitude": lat,
            "longitude": lon,
            "start_date": start,
            "end_date": end,
            "hourly": ",".join(HOURLY_VARS),
            "timezone": "UTC",
            "windspeed_unit": "ms",
        },
        timeout=180,
    )
    payload = r.json()["hourly"]
    df = pd.DataFrame(payload)
    df["time"] = pd.to_datetime(df["time"])
    return df.set_index("time")


def fetch_site_weather(site, tz_offset_hours, start_year, end_year, use_cache=True):
    """
    Returns hourly weather for one site, indexed by LOCAL STANDARD time.

    Columns: ghi, dni, dhi, temp_air, wind_speed (W/m2, W/m2, W/m2, degC, m/s).

    The archive is requested in two-year blocks; Open-Meteo serves long ranges
    but splitting keeps each response small and makes partial failures cheap
    to retry.
    """
    key = f"weather_{site['id']}_{start_year}_{end_year}"
    if use_cache:
        cached = cache_read(key)
        if cached is not None:
            return cached

    blocks = []
    year = start_year
    while year <= end_year:
        block_end = min(year + 1, end_year)
        print(f"    fetching {site['id']} {year}-{block_end} ...")
        blocks.append(
            _fetch_block(
                site["latitude"],
                site["longitude"],
                f"{year}-01-01",
                f"{block_end}-12-31",
            )
        )
        year = block_end + 1

    df = pd.concat(blocks).sort_index()
    df = df[~df.index.duplicated(keep="first")]

    df = df.rename(
        columns={
            "shortwave_radiation": "ghi",
            "direct_normal_irradiance": "dni",
            "diffuse_radiation": "dhi",
            "temperature_2m": "temp_air",
            "wind_speed_10m": "wind_speed",
        }
    )

    # Open-Meteo stamps each hourly value at the START of the interval and
    # reports the mean over that hour. pvlib's solar-position routines want a
    # representative instant, so we evaluate at the interval midpoint (+30 min)
    # while keeping the label at the interval start.
    df.index = utc_to_local_standard(df.index, tz_offset_hours)
    df.index.name = "Time"

    df = df[["ghi", "dni", "dhi", "temp_air", "wind_speed"]].astype("float64")
    cache_write(key, df)
    return df

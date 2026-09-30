"""
Shared helpers for the dataset builder: config loading, HTTP with retry,
local-standard-time handling and season assignment.
"""

import io
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yaml

ROOT = Path(__file__).resolve().parent
CONFIG_DIR = ROOT / "config"
OUT_DIR = ROOT.parent / "data" / "dataset_v1"
CACHE_DIR = ROOT / ".cache"

SEASONS = ["Spring", "Summer", "Fall", "Winter"]
HOURS = list(range(24))
HOUR_COLS = [f"Hour_{h}" for h in HOURS]


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
def load_config():
    """Loads sites.yaml and projection.yaml into a single dict."""
    with open(CONFIG_DIR / "sites.yaml") as f:
        sites = yaml.safe_load(f)
    with open(CONFIG_DIR / "projection.yaml") as f:
        proj = yaml.safe_load(f)
    return {"sites": sites, "projection": proj}


def iter_sites(cfg):
    """Yields (region_key, region_dict, site_dict) for every configured site."""
    for region_key, region in cfg["sites"]["regions"].items():
        for site in region["sites"]:
            yield region_key, region, site


def site_tz_offset(region, site):
    """
    Returns the site's local STANDARD-time UTC offset in hours.

    Defined on the site where markets inside one region sit in different time
    zones (the US case), otherwise inherited from the region (the DE case).
    """
    if "tz_standard_offset_hours" in site:
        return site["tz_standard_offset_hours"]
    return region["tz_standard_offset_hours"]


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------
_SESSION = requests.Session()
_SESSION.headers.update(
    {"User-Agent": "energy-storage-cost-calculator/dataset_builder (academic research)"}
)


def http_get(url, params=None, tries=4, backoff=3.0, timeout=120, stream=False):
    """GET with exponential backoff. Raises on final failure."""
    last = None
    for attempt in range(tries):
        try:
            r = _SESSION.get(url, params=params, timeout=timeout, stream=stream)
            if r.status_code == 429:
                # Rate limited: honour Retry-After when the server sends it,
                # otherwise wait much longer than for an ordinary error.
                wait = float(r.headers.get("Retry-After", backoff * 10 * (attempt + 1)))
                print(f"      rate limited, waiting {wait:.0f}s ...")
                time.sleep(wait)
                last = RuntimeError("429 Too Many Requests")
                continue
            r.raise_for_status()
            return r
        except Exception as exc:              # noqa: BLE001 - retry anything transient
            last = exc
            if attempt < tries - 1:
                time.sleep(backoff * (2 ** attempt))
    raise RuntimeError(f"GET failed after {tries} tries: {url}\n  last error: {last}")


def http_get_zip_csvs(url, params=None, **kw):
    """Downloads a zip archive and returns {member_name: DataFrame} for its CSVs."""
    r = http_get(url, params=params, **kw)
    out = {}
    with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
        for name in zf.namelist():
            if name.lower().endswith(".csv"):
                with zf.open(name) as fh:
                    out[name] = pd.read_csv(fh)
    return out


# ---------------------------------------------------------------------------
# Time
# ---------------------------------------------------------------------------
def utc_to_local_standard(utc_index, offset_hours):
    """
    Converts a tz-naive UTC DatetimeIndex to local STANDARD time.

    Local standard time (never daylight time) is used everywhere in this
    dataset so that every calendar day has exactly 24 hours. Without this, the
    24-column Hour_0..Hour_23 scenario format cannot represent the 23-hour and
    25-hour DST transition days, and generation and prices silently misalign
    by one hour for half the year.
    """
    return utc_index + pd.Timedelta(hours=offset_hours)


def assign_season(ts, use_astronomical=True):
    """
    Maps a timestamp to one of Spring/Summer/Fall/Winter.

    The astronomical definition reproduces the boundaries used by the
    project's original scenario_generation notebook, so scenario files built
    here remain directly comparable with earlier runs.
    """
    m, d = ts.month, ts.day
    if use_astronomical:
        if (m == 12 and d >= 21) or m in (1, 2) or (m == 3 and d <= 20):
            return "Winter"
        if (m == 3 and d >= 21) or m in (4, 5) or (m == 6 and d <= 20):
            return "Spring"
        if (m == 6 and d >= 21) or m in (7, 8) or (m == 9 and d <= 22):
            return "Summer"
        return "Fall"
    # Meteorological
    if m in (12, 1, 2):
        return "Winter"
    if m in (3, 4, 5):
        return "Spring"
    if m in (6, 7, 8):
        return "Summer"
    return "Fall"


def add_season_column(df, time_col="Time", use_astronomical=True):
    """Adds Date and Season columns derived from `time_col`."""
    out = df.copy()
    out["Date"] = out[time_col].dt.normalize()
    out["Season"] = out[time_col].map(lambda t: assign_season(t, use_astronomical))
    return out


def ensure_dirs(*paths):
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Balancing legs
# ---------------------------------------------------------------------------
def _zero_fill(x):
    """NaN -> 0.0 for either a pandas object or a plain ndarray."""
    if x is None:
        return None
    if hasattr(x, "fillna"):
        return x.fillna(0.0)
    return np.nan_to_num(np.asarray(x, dtype=float), nan=0.0)


def form_balancing_legs(da, balancing_cfg, spread_scale, floor,
                        reg_up=None, reg_dn=None, reg_cap=None):
    """
    Builds the (D, UP, DW) triple from a day-ahead price and whatever
    regulation series the market publishes.

    Works elementwise, so the same code serves both the deterministic path
    (hourly Series covering a whole year) and the stochastic path (a single
    sampled 24-vector as a plain ndarray). Keeping ONE implementation matters:
    the two paths must agree exactly in the mean, otherwise a v1-vs-v2
    comparison measures a code difference rather than the added price
    dispersion.

    The three modes mirror what each market actually clears; see
    build_price_table's docstring for the full rationale.

    `floor` is applied to the DW leg only, exactly as in the deterministic
    path: D has already been floored upstream by project_prices, and UP lies
    above D by construction.
    """
    mode = balancing_cfg["mode"]

    if mode == "native":
        up = da + _zero_fill(reg_up) * spread_scale
        dw = da - _zero_fill(reg_dn) * spread_scale
    elif mode == "ratio_plus_regulation":
        reg = _zero_fill(reg_cap) * spread_scale
        up = da + balancing_cfg["k_up"] * reg
        dw = da - balancing_cfg["k_dw"] * reg
    elif mode == "ratio":
        base_up = balancing_cfg["up_over_da"]
        base_dw = balancing_cfg["dw_over_da"]
        # Scale the SPREAD around the day-ahead price, not the price itself,
        # so spread_scale cannot move the energy price level.
        da_abs = da.abs() if hasattr(da, "abs") else np.abs(da)
        up = da + (base_up - 1.0) * spread_scale * da_abs
        dw = da - (1.0 - base_dw) * spread_scale * da_abs
    else:
        raise ValueError(f"unknown balancing mode: {mode}")

    dw = dw.clip(lower=floor) if isinstance(dw, (pd.Series, pd.DataFrame)) \
        else np.clip(dw, floor, None)
    return da, up, dw


def price_columns_for_mode(mode):
    """
    The raw market series a given balancing mode consumes.

    This is the set that has to be sampled jointly with generation: the legs
    are deterministic functions of these, so sampling them and then forming
    the legs keeps UP > D > DW valid in every single scenario.
    """
    if mode == "native":
        return ["da", "reg_up", "reg_dn"]
    if mode == "ratio_plus_regulation":
        return ["da", "reg_cap"]
    if mode == "ratio":
        return ["da"]
    raise ValueError(f"unknown balancing mode: {mode}")


# ---------------------------------------------------------------------------
# Cache (gzipped CSV, so the builder needs no parquet engine)
# ---------------------------------------------------------------------------
def cache_path(name):
    ensure_dirs(CACHE_DIR)
    return CACHE_DIR / f"{name}.csv.gz"


def cache_read(name):
    """Reads a cached time-indexed DataFrame, or returns None if absent."""
    p = cache_path(name)
    if not p.exists():
        return None
    df = pd.read_csv(p, index_col=0, parse_dates=[0])
    df.index.name = "Time"
    return df


def cache_write(name, df):
    df.to_csv(cache_path(name))

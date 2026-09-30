"""
Step 5 - Fetch observed 2025 market prices, and Step 6 - project them to
2030 / 2040 / 2050.

Observed sources (all keyless):
  DE-LU   energy-charts.info /price  (Fraunhofer ISE, CC-BY-4.0, sourced from
          Bundesnetzagentur SMARD / EPEX SPOT day-ahead auction)
  CAISO   OASIS SingleZip: PRC_LMP (DAM LMP at the node) and PRC_AS
          (DAM Regulation Up / Regulation Down clearing prices)
  NYISO   MIS public CSV archive: damlbmp (zonal DAM LBMP) and damasp
          (DAM ancillary service prices incl. NYCA Regulation Capacity)

Everything is returned indexed by LOCAL STANDARD time so it aligns hour-for-hour
with the generation profiles.
"""

import time

import numpy as np
import pandas as pd

from .common import (
    cache_read,
    cache_write,
    http_get,
    http_get_zip_csvs,
    utc_to_local_standard,
)

def _assert_year_complete(df, column, year, label, min_hours=8600):
    """
    Guards against silently incomplete price years.

    A partial year is far more dangerous than a failed one: it still produces
    plausible-looking output, but with whole months missing the annual mean and
    the observed extremes are both wrong, and every downstream cluster average
    inherits the error.
    """
    n = int(df[column].notna().sum())
    if n < min_hours:
        missing = sorted(
            set(range(1, 13))
            - set(df.loc[df[column].notna()].index.month.unique().tolist())
        )
        raise RuntimeError(
            f"{label} {year}: only {n} hours of '{column}' (expected ~8760). "
            f"Months with no data: {missing or 'none - partial months'}"
        )
    print(f"    {label} {year}: {n} hours of '{column}' retrieved")


ENERGY_CHARTS_URL = "https://api.energy-charts.info/price"
CAISO_URL = "http://oasis.caiso.com/oasisapi/SingleZip"
NYISO_BASE = "http://mis.nyiso.com/public/csv"


# ===========================================================================
# 5a. Germany - DE-LU day-ahead
# ===========================================================================
def fetch_de_day_ahead(year, tz_offset_hours, use_cache=True):
    """
    Returns a Series of DE-LU day-ahead prices (EUR/MWh) indexed by local
    standard time.

    Note: from 1 October 2025 the German day-ahead auction settles on 15-minute
    MTUs. Sub-hourly values are averaged to hourly so the whole year is on one
    resolution, which is what the 24-column model format requires.
    """
    key = f"price_DE_{year}"
    if use_cache:
        cached = cache_read(key)
        if cached is not None:
            return cached["price"]

    # One request for the whole year: energy-charts serves it in a single
    # response and rate-limits (HTTP 429) aggressively on rapid month-by-month
    # polling.
    print(f"    DE day-ahead {year}-01-01 .. {year}-12-31")
    payload = http_get(
        ENERGY_CHARTS_URL,
        params={
            "bzn": "DE-LU",
            "start": f"{year}-01-01",
            "end": f"{year}-12-31",
        },
        timeout=180,
    ).json()
    idx = pd.to_datetime(payload["unix_seconds"], unit="s")
    s = pd.Series(payload["price"], index=idx, name="price")
    s = s[~s.index.duplicated(keep="first")].sort_index()
    s.index = utc_to_local_standard(s.index, tz_offset_hours)
    s = s.resample("1h").mean()                      # collapse any 15-min MTUs
    s.index.name = "Time"
    _assert_year_complete(s.to_frame(), "price", year, "DE-LU")
    cache_write(key, s.to_frame())
    return s


# ===========================================================================
# 5b. CAISO - DAM LMP + native Regulation Up / Regulation Down
# ===========================================================================
def _caiso_query(queryname, start, end, extra, tries=5):
    """
    One OASIS SingleZip call, with retry on an empty result.

    OASIS throttles to roughly 1 request / 5 s per IP. When throttled it still
    answers HTTP 200, but the zip contains an XML error document instead of a
    CSV. Treating that as "no data for this month" silently drops whole months
    - during this build it dropped May, July, August and October 2025, i.e.
    precisely the high-price summer, which pulled the annual mean down and cut
    the observed maximum roughly in half. So an empty result is retried with
    escalating backoff and then raised, never swallowed.
    """
    params = {
        "queryname": queryname,
        "version": 12,
        "startdatetime": start.strftime("%Y%m%dT%H:%M-0000"),
        "enddatetime": end.strftime("%Y%m%dT%H:%M-0000"),
        "market_run_id": "DAM",
        "resultformat": 6,
        **extra,
    }
    for attempt in range(tries):
        csvs = http_get_zip_csvs(CAISO_URL, params=params, timeout=300)
        time.sleep(6)
        if csvs:
            return pd.concat(csvs.values(), ignore_index=True)
        wait = 20 * (attempt + 1)
        print(f"      OASIS returned no CSV ({queryname}); retrying in {wait}s")
        time.sleep(wait)
    raise RuntimeError(
        f"OASIS returned no data for {queryname} {start:%Y-%m-%d}..{end:%Y-%m-%d} "
        f"after {tries} attempts"
    )


def fetch_caiso_prices(site, year, use_cache=True):
    """
    Returns a DataFrame indexed by local standard time (PST) with columns
    da (USD/MWh), reg_up (USD/MW-h), reg_dn (USD/MW-h).

    OASIS caps each query at 31 days, so this loops month by month.
    """
    key = f"price_CAISO_{site['id']}_{year}"
    if use_cache:
        cached = cache_read(key)
        if cached is not None:
            return cached

    tz = site["tz_standard_offset_hours"]
    lmp_parts, as_parts = [], []

    market_tz = site.get("market_timezone", "America/Los_Angeles")

    for month in range(1, 13):
        # Query windows must be built in the market's REAL timezone, not in
        # fixed standard time. OASIS caps a query at 31 operating days; during
        # Pacific daylight time a fixed UTC-8 window over a 31-day month starts
        # at 01:00 local and therefore touches 32 operating days, which OASIS
        # rejects with an XML error inside an HTTP 200 zip. That is exactly why
        # only the 31-day DST months (May, Jul, Aug, Oct) failed on the first
        # build while Jan, Mar and Dec succeeded.
        start_local = pd.Timestamp(year=year, month=month, day=1, tz=market_tz)
        end_local = (start_local + pd.offsets.MonthBegin(1)).tz_convert(market_tz)
        start = start_local.tz_convert("UTC").tz_localize(None)
        end = end_local.tz_convert("UTC").tz_localize(None)
        print(f"    CAISO {start_local.date()} .. {end_local.date()}")

        lmp = _caiso_query(
            "PRC_LMP", start, end,
            {"node": site["pricing_node"]},
        )
        lmp = lmp[lmp["LMP_TYPE"] == "LMP"]
        lmp_parts.append(lmp[["INTERVALSTARTTIME_GMT", "MW"]])

        # Each nested AS region is queried separately: an anc_region=ALL query
        # over a multi-day window comes back truncated.
        for region_name in site["as_regions"]:
            asp = _caiso_query(
                "PRC_AS", start, end,
                {"anc_type": "ALL", "anc_region": region_name},
            )
            asp = asp[asp["ANC_TYPE"].isin(["RU", "RD"])]
            as_parts.append(asp[["INTERVALSTARTTIME_GMT", "ANC_TYPE", "MW"]])

    def _to_local(frame, value_name, aggregate="first"):
        idx = pd.to_datetime(frame["INTERVALSTARTTIME_GMT"], utc=True).dt.tz_localize(None)
        out = pd.Series(frame["MW"].to_numpy(), index=idx, name=value_name)
        if aggregate == "sum":
            # Nested AS regions: add the shadow prices of every region the
            # resource sits inside, rather than de-duplicating them away.
            out = out.groupby(level=0).sum()
        else:
            out = out[~out.index.duplicated(keep="first")]
        out = out.sort_index()
        out.index = utc_to_local_standard(out.index, tz)
        return out.rename(value_name)

    da = _to_local(pd.concat(lmp_parts, ignore_index=True), "da")

    asdf = pd.concat(as_parts, ignore_index=True)
    reg_up = _to_local(asdf[asdf["ANC_TYPE"] == "RU"], "reg_up", aggregate="sum")
    reg_dn = _to_local(asdf[asdf["ANC_TYPE"] == "RD"], "reg_dn", aggregate="sum")

    df = pd.concat([da, reg_up, reg_dn], axis=1).sort_index()
    df = df.resample("1h").mean()
    df.index.name = "Time"
    _assert_year_complete(df, "da", year, "CAISO")
    cache_write(key, df)
    return df


# ===========================================================================
# 5c. NYISO - zonal DAM LBMP + NYCA Regulation Capacity
# ===========================================================================
def _nyiso_month(kind, member_suffix, year, month):
    """Downloads one monthly NYISO MIS archive and concatenates its daily CSVs."""
    stamp = f"{year}{month:02d}01"
    url = f"{NYISO_BASE}/{kind}/{stamp}{member_suffix}_csv.zip"
    csvs = http_get_zip_csvs(url, timeout=180)
    time.sleep(0.5)
    return pd.concat(csvs.values(), ignore_index=True)


def _nyiso_localise(frame, tz_offset_hours):
    """
    Converts NYISO local clock timestamps to local standard time.

    The two NYISO feeds are not consistent: `damasp` carries an explicit
    EST/EDT column, `damlbmp` does not. Both paths are handled:

      * with the column - use it directly (exact, no inference)
      * without        - localise to America/New_York and let pandas resolve
                         the ambiguous autumn hour from row order, falling
                         back to DST-first if the month is not a clean run

    Either way the result is local STANDARD time, so DST days end up with 24
    rows like every other day.
    """
    ts = pd.to_datetime(frame["Time Stamp"], format="%m/%d/%Y %H:%M")

    if "Time Zone" in frame.columns:
        offset = np.where(frame["Time Zone"].astype(str).str.strip() == "EDT", 4, 5)
        utc = pd.DatetimeIndex(ts + pd.to_timedelta(offset, unit="h"))
    else:
        idx = pd.DatetimeIndex(ts)
        try:
            local = idx.tz_localize(
                "America/New_York", ambiguous="infer", nonexistent="shift_forward"
            )
        except (pd.errors.OutOfBoundsDatetime, ValueError):
            local = idx.tz_localize(
                "America/New_York", ambiguous=True, nonexistent="shift_forward"
            )
        utc = local.tz_convert("UTC").tz_localize(None)

    return utc_to_local_standard(utc, tz_offset_hours)


def fetch_nyiso_prices(site, year, use_cache=True):
    """
    Returns a DataFrame indexed by local standard time (EST) with columns
    da (USD/MWh) and reg_cap (USD/MW-h).

    NYISO procures a single symmetric regulation product (NYCA Regulation
    Capacity), so unlike CAISO there is no native up/down pair. The symmetric
    price is carried through and split into lambda_UP / lambda_DW in
    build_price_table() using the k_up / k_dw coefficients in projection.yaml.
    """
    key = f"price_NYISO_{site['id']}_{year}"
    if use_cache:
        cached = cache_read(key)
        if cached is not None:
            return cached

    tz = site["tz_standard_offset_hours"]
    da_parts, as_parts = [], []

    for month in range(1, 13):
        print(f"    NYISO {year}-{month:02d}")
        lbmp = _nyiso_month("damlbmp", "damlbmp_zone", year, month)
        lbmp = lbmp[lbmp["Name"].str.strip() == site["pricing_zone"]]
        da_parts.append(lbmp)

        asp = _nyiso_month("damasp", "damasp", year, month)
        # Regulation capacity clears statewide; any zone row carries the same
        # NYCA price, so one zone is taken to avoid duplicating timestamps.
        asp = asp[asp["Name"].str.strip() == site["pricing_zone"]]
        as_parts.append(asp)

    lbmp = pd.concat(da_parts, ignore_index=True)
    da = pd.Series(
        lbmp["LBMP ($/MWHr)"].to_numpy(),
        index=_nyiso_localise(lbmp, tz),
        name="da",
    )

    asp = pd.concat(as_parts, ignore_index=True)
    reg = pd.Series(
        asp["NYCA Regulation Capacity ($/MWHr)"].to_numpy(),
        index=_nyiso_localise(asp, tz),
        name="reg_cap",
    )

    df = pd.concat(
        [
            da[~da.index.duplicated(keep="first")],
            reg[~reg.index.duplicated(keep="first")],
        ],
        axis=1,
    ).sort_index()
    df = df.resample("1h").mean()
    df.index.name = "Time"
    _assert_year_complete(df, "da", year, "NYISO")
    cache_write(key, df)
    return df


# ===========================================================================
# 6. Projection of observed prices to future years
# ===========================================================================
def project_prices(da_base, pv_profile, market, target_year, base_year, price_cfg):
    """
    Transforms an observed base-year day-ahead series into a target-year series.

    Two independent, separately switchable steps:

      LEVEL   p1 = p0 * level_factor[target] / level_factor[base]

      SHAPE   p2 = p1 - slope * d_share * (pv_norm - mean(pv_norm)) * |mean(p1)|

              where d_share is the growth in the solar share of annual
              generation between base and target year, and pv_norm is the
              plant's normalised output. Hours with above-average solar are
              pushed down and hours with no solar are lifted, which is the
              merit-order effect that produces the deepening midday trough and
              the rising count of negative-price hours.

    The result is re-levelled after the shape step so the annual mean still
    matches the level target, then floored at the market's price cap.

    Parameters
    ----------
    da_base : Series   observed base-year day-ahead prices, local standard time
    pv_profile : Series  normalised (0-1) plant output on the SAME index
    market : str       key into level_factor / solar_share / floor ("DE",
                       "CAISO", "NYISO")
    """
    lf = price_cfg["level_factor"][market]
    level = lf[target_year] / lf[base_year]
    p = da_base * level

    shares = price_cfg["solar_share"][market]
    d_share = shares[target_year] - shares[base_year]

    if abs(d_share) > 1e-9:
        pv = pv_profile.reindex(p.index).fillna(0.0)
        scale = abs(p.mean())
        adjustment = price_cfg["merit_order_slope"] * d_share * (pv - pv.mean()) * scale
        p = p - adjustment
        # Re-level: the shape step is mean-preserving only if pv.mean() is
        # exact, so renormalise explicitly.
        target_mean = da_base.mean() * level
        if abs(p.mean()) > 1e-9:
            p = p + (target_mean - p.mean())

    return p.clip(lower=price_cfg["floor"][market])

"""
Step 2 - Convert irradiance into an hourly AC generation profile with pvlib,
then Step 3 - project that profile to 2030 / 2040 / 2050.

Chain (pvlib 0.13+):
    solar position (SPA)
 -> plane-of-array irradiance (Hay-Davies transposition)
 -> cell temperature (SAPM, open-rack glass/glass)
 -> DC power (PVWatts single-diode-free model, gamma_pdc = -0.0035 /K)
 -> system losses (NREL PVWatts v5 default stack, 14%)
 -> AC power with inverter clipping at nameplate (PVWatts inverter)

Hay-Davies rather than Perez: Perez needs an airmass and dni_extra term and is
more sensitive to the DNI/DHI split, which in a coarse reanalysis is itself
modelled rather than measured. Hay-Davies is the more defensible choice at
ERA5 resolution and the difference in annual yield is well under 1%.

PROJECTION (Step 3). A specific plant's future output is not a forecast of a
growing fleet. Three deterministic factors are applied to the 10-year weather
ensemble:
    CF_target(t) = CF_weather(t) * (1-d)^(Y - COD) * climate(Y) * repower(Y)
This is what replaces year-as-a-feature extrapolation, which a gradient-boosted
tree cannot do: every split on `Year` saturates at the last training year, so a
2050 prediction is numerically the 2024 leaf value.
"""

import numpy as np
import pandas as pd
import pvlib


def _poa_irradiance(site, weather, tz_offset_hours):
    """
    Computes plane-of-array global irradiance for fixed or tracked arrays.

    `weather` is indexed by LOCAL STANDARD time, but pvlib interprets a
    timezone-naive index as UTC. The index is therefore converted back to UTC
    before the solar-position call and the result re-labelled. Skipping this
    silently rotates the modelled sun by the site's UTC offset - a 1-hour
    error in Germany, an 8-hour error in California, which lands solar noon
    near sunrise and roughly halves the modelled yield.
    """
    location = pvlib.location.Location(
        latitude=site["latitude"],
        longitude=site["longitude"],
        altitude=site.get("elevation_m", 0),
    )

    # Local standard -> UTC, then evaluate mid-interval: Open-Meteo values are
    # hour-means labelled at the interval start.
    utc_index = weather.index - pd.Timedelta(hours=tz_offset_hours)
    solpos = location.get_solarposition(utc_index + pd.Timedelta(minutes=30))
    solpos.index = weather.index

    dni_extra = pd.Series(
        pvlib.irradiance.get_extra_radiation(utc_index).to_numpy(),
        index=weather.index,
    )

    if site["mount"] == "single-axis":
        tracking = pvlib.tracking.singleaxis(
            apparent_zenith=solpos["apparent_zenith"],
            solar_azimuth=solpos["azimuth"],
            axis_tilt=site.get("axis_tilt_deg", 0),
            axis_azimuth=site.get("axis_azimuth_deg", 180),
            max_angle=site.get("max_tracker_angle_deg", 60),
            backtrack=site.get("backtrack", True),
            gcr=site.get("gcr", 0.35),
        )
        # Nighttime / sun-below-horizon rows come back NaN; park the array flat.
        surface_tilt = tracking["surface_tilt"].fillna(0.0)
        surface_azimuth = tracking["surface_azimuth"].fillna(180.0)
    else:
        surface_tilt = pd.Series(site["tilt_deg"], index=weather.index)
        surface_azimuth = pd.Series(site["azimuth_deg"], index=weather.index)

    poa = pvlib.irradiance.get_total_irradiance(
        surface_tilt=surface_tilt,
        surface_azimuth=surface_azimuth,
        solar_zenith=solpos["apparent_zenith"],
        solar_azimuth=solpos["azimuth"],
        dni=weather["dni"],
        ghi=weather["ghi"],
        dhi=weather["dhi"],
        dni_extra=dni_extra,
        model="haydavies",
    )
    return poa, surface_tilt, surface_azimuth


def simulate_plant(site, weather, system_losses_fraction, tz_offset_hours):
    """
    Returns a DataFrame with the plant's hourly AC power and capacity factor
    over the whole weather record.

    Columns: poa_global (W/m2), temp_cell (degC), p_ac_mw (MW), cf (0-1).
    """
    poa, surface_tilt, _ = _poa_irradiance(site, weather, tz_offset_hours)

    temp_params = pvlib.temperature.TEMPERATURE_MODEL_PARAMETERS["sapm"][
        "open_rack_glass_glass"
    ]
    temp_cell = pvlib.temperature.sapm_cell(
        poa_global=poa["poa_global"],
        temp_air=weather["temp_air"],
        wind_speed=weather["wind_speed"],
        **temp_params,
    )

    # PVWatts DC model. pdc0 is expressed in MW so the result is already in MW.
    pdc = pvlib.pvsystem.pvwatts_dc(
        effective_irradiance=poa["poa_global"],
        temp_cell=temp_cell,
        pdc0=site["dc_capacity_mwp"],
        gamma_pdc=-0.0035,
    )
    pdc = pdc.clip(lower=0.0) * (1.0 - system_losses_fraction)

    # PVWatts inverter, clipping at the AC nameplate (this is what makes the
    # DC:AC ratio matter and is why midday summer profiles flat-top).
    p_ac = pvlib.inverter.pvwatts(
        pdc=pdc,
        pdc0=site["ac_capacity_mw"] / 0.96,   # nominal DC input at rated AC
        eta_inv_nom=0.96,
    )
    p_ac = p_ac.clip(lower=0.0, upper=site["ac_capacity_mw"])

    return pd.DataFrame(
        {
            "poa_global": poa["poa_global"],
            "temp_cell": temp_cell,
            "p_ac_mw": p_ac,
            "cf": p_ac / site["ac_capacity_mw"],
        }
    )


def project_to_year(sim, site, region_key, target_year, gen_cfg):
    """
    Applies degradation, climate trend and repowering to produce the plant's
    hourly MW profile for `target_year`, keeping all weather years.

    Returns a DataFrame indexed by the original (2015-2024) local-standard
    timestamps with columns p_ac_mw and cf, representing "what this plant
    would produce in `target_year` if that year's weather were each of the
    observed historical years in turn".
    """
    cod = site["commissioning_year"]
    years_of_service = max(0, target_year - cod)
    degradation = (1.0 - gen_cfg["degradation_rate_per_year"]) ** years_of_service

    climate = gen_cfg["irradiance_trend_factor"][region_key][target_year]
    repower = gen_cfg["repowering_factor"][target_year]

    factor = degradation * climate * repower

    out = sim[["p_ac_mw", "cf"]] * factor
    # Degradation cannot lift output above the inverter nameplate; clipping is
    # re-applied because the climate/repowering terms can exceed 1.0.
    out["p_ac_mw"] = out["p_ac_mw"].clip(upper=site["ac_capacity_mw"])
    out["cf"] = out["p_ac_mw"] / site["ac_capacity_mw"]

    out.attrs["projection_factor"] = factor
    out.attrs["degradation"] = degradation
    out.attrs["climate"] = climate
    out.attrs["repowering"] = repower
    out.attrs["years_of_service"] = years_of_service
    return out


def annual_summary(sim, site):
    """Per-weather-year yield and capacity factor, for the provenance report."""
    g = sim.groupby(sim.index.year)
    return pd.DataFrame(
        {
            "energy_gwh": g["p_ac_mw"].sum() / 1000.0,
            "capacity_factor": g["cf"].mean(),
            "peak_mw": g["p_ac_mw"].max(),
            "hours_above_90pct": g["cf"].apply(lambda s: int((s > 0.9).sum())),
        }
    ).assign(ac_capacity_mw=site["ac_capacity_mw"])

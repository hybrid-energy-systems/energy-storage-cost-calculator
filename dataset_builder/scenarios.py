"""
Step 4 - Cluster days into representative days and record the day -> cluster
mapping, and Step 7 - emit scenario and price tables in the exact format
src/loader.py expects.

Pipeline per site and target year:

  1. pivot the hourly profile into daily 24-vectors            (N days x 24)
  2. split by season
  3. shape-normalise each day (divide by its own daily max) so clustering
     separates PROFILE SHAPE (clear / overcast / intermittent) rather than
     merely sorting days by how sunny they were
  4. KMeans, k = 3 per season; cluster probability = share of days
  5. record the day -> cluster mapping for every calendar day
  6. per cluster, fit a PCA on the UNNORMALISED profiles and sample
     n_scenarios draws from a multivariate normal in principal-component
     space, then inverse-transform back to 24-hour profiles
  7. map the base-year prices onto the same clusters, so prices and
     generation describe the same days

Step 7 is the part the project's previous static market_prices.csv did not do.
Because a cluster is a weather regime, the price profile of a "clear summer
day" cluster is not the price profile of an "overcast summer day" cluster;
averaging prices within cluster keeps that correlation intact.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from .common import (
    HOUR_COLS,
    SEASONS,
    add_season_column,
    assign_season,
    form_balancing_legs,
)

_EPS = 1e-9


# ---------------------------------------------------------------------------
# Daily profile matrices
# ---------------------------------------------------------------------------
def to_daily_profiles(series, use_astronomical=True, value_name="value"):
    """
    Reshapes an hourly Series indexed by local standard time into one row per
    day with 24 hourly columns.

    Days that do not have all 24 hours (the first/last day of a fetch window)
    are dropped rather than padded.
    """
    df = pd.DataFrame({value_name: series})
    df["Time"] = df.index
    df = add_season_column(df, "Time", use_astronomical)
    df["Hour"] = df["Time"].dt.hour

    wide = df.pivot_table(
        index=["Date", "Season"], columns="Hour", values=value_name, aggfunc="mean"
    )
    wide = wide.reindex(columns=range(24))
    wide = wide.dropna(how="any")
    return wide


# ---------------------------------------------------------------------------
# Step 4 - clustering and the day -> cluster map
# ---------------------------------------------------------------------------
def fit_season_clusters(daily, clustering_cfg):
    """
    Fits one KMeans per season on shape-normalised daily profiles.

    Returns {season: {"model", "scaler", "labels", "probs", "profiles"}}.
    Clusters are relabelled so that cluster 0 is the LOWEST-yield regime and
    the highest index the highest-yield one. Without this, KMeans label order
    is arbitrary and cluster 1 means something different in every season and
    every site, which makes the output tables impossible to read.
    """
    k = clustering_cfg["n_clusters_per_season"]
    out = {}

    for season in SEASONS:
        block = daily.loc[daily.index.get_level_values("Season") == season]
        if block.empty:
            continue

        peak = block.max(axis=1).replace(0.0, np.nan)
        normed = block.div(peak, axis=0).fillna(0.0)

        scaler = StandardScaler()
        scaled = scaler.fit_transform(normed)

        km = KMeans(
            n_clusters=k,
            random_state=clustering_cfg["random_state"],
            n_init=10,
        )
        raw_labels = km.fit_predict(scaled)

        # Deterministic relabelling by mean daily energy.
        order = (
            pd.Series(block.sum(axis=1).to_numpy())
            .groupby(raw_labels)
            .mean()
            .sort_values()
            .index.to_numpy()
        )
        remap = {old: new for new, old in enumerate(order)}
        labels = np.array([remap[v] for v in raw_labels])

        probs = pd.Series(labels).value_counts(normalize=True).sort_index()

        out[season] = {
            "model": km,
            "scaler": scaler,
            "remap": remap,
            "labels": labels,
            "probs": {int(c): float(p) for c, p in probs.items()},
            "profiles": block,
        }
    return out


def build_day_cluster_map(daily, clusters, site_id, region_key, target_year):
    """
    Returns the explicit day -> cluster mapping, one row per calendar day.

    This is the auditable link between the raw weather record and the 12
    representative days the optimisation actually sees.
    """
    rows = []
    for season, info in clusters.items():
        block = info["profiles"]
        energy = block.sum(axis=1)
        peak = block.max(axis=1)
        for (date, _season), label, e, p in zip(
            block.index, info["labels"], energy, peak
        ):
            rows.append(
                {
                    "Region": region_key,
                    "Site": site_id,
                    "Target_Year": target_year,
                    "Date": pd.Timestamp(date).date(),
                    "Weather_Year": pd.Timestamp(date).year,
                    "Season": season,
                    "Cluster": int(label),
                    "Cluster_Prob": info["probs"][int(label)],
                    "Daily_Energy_MWh": round(float(e), 3),
                    "Peak_MW": round(float(p), 3),
                }
            )
    return pd.DataFrame(rows).sort_values(["Date"]).reset_index(drop=True)


def assign_days_to_clusters(daily, clusters):
    """
    Assigns days that were NOT part of the fit (e.g. the price base year) to
    the already-fitted clusters, using the same shape normalisation and the
    same label remapping.
    """
    assignments = {}
    for season, info in clusters.items():
        block = daily.loc[daily.index.get_level_values("Season") == season]
        if block.empty:
            continue
        peak = block.max(axis=1).replace(0.0, np.nan)
        normed = block.div(peak, axis=0).fillna(0.0)
        scaled = info["scaler"].transform(normed)
        raw = info["model"].predict(scaled)
        labels = np.array([info["remap"][v] for v in raw])
        for (date, _s), lab in zip(block.index, labels):
            assignments[pd.Timestamp(date).date()] = (season, int(lab))
    return assignments


# ---------------------------------------------------------------------------
# Step 6 - PCA scenario sampling
# ---------------------------------------------------------------------------
def generate_scenarios(clusters, clustering_cfg, ac_capacity_mw, scale_to_mw=None,
                       return_internals=False):
    """
    Produces the Season / Cluster / Scenario_ID / Cluster_Prob / Hour_0..23
    table consumed by src/loader.py::load_and_process_scenario_data.

    Night hours are zeroed using a mask DERIVED FROM THE DATA (hours in which
    the cluster never produced), not a hard-coded hour list. A fixed
    "hours 22-04 are night" rule is wrong for a 34 degN Californian site and
    for a 52 degN German site at the same time; deriving it per cluster makes
    the same code correct at every latitude.

    `return_internals` additionally returns, per (season, cluster), the fitted
    PCA and the principal-component scores that produced each scenario. The
    stochastic price path needs them: a price draw is conditioned on the SAME
    scores as the generation draw it accompanies, which is what preserves the
    generation-price correlation within a cluster. It changes nothing about
    the emitted table -- the default path is untouched, so dataset_v1 stays
    reproducible byte for byte.
    """
    n_scen = clustering_cfg["n_scenarios_per_cluster"]
    n_comp = clustering_cfg["pca_components"]
    rng = np.random.default_rng(clustering_cfg["random_state"])

    scale = 1.0
    if scale_to_mw:
        scale = scale_to_mw / ac_capacity_mw

    rows = []
    internals = {}
    for season in SEASONS:
        if season not in clusters:
            continue
        info = clusters[season]
        block = info["profiles"]
        labels = info["labels"]

        for cluster_id in sorted(info["probs"]):
            member = block.to_numpy()[labels == cluster_id]
            pca, sampled = None, None
            if member.shape[0] < 2:
                # Degenerate cluster: repeat the single observed day.
                draws = np.repeat(member, n_scen, axis=0)
            else:
                pca = PCA(n_components=min(n_comp, member.shape[0], member.shape[1]))
                scores = pca.fit_transform(member)
                cov = np.cov(scores.T)
                cov = np.atleast_2d(cov)
                # Guard against a numerically non-PSD covariance.
                cov = cov + np.eye(cov.shape[0]) * _EPS
                sampled = rng.multivariate_normal(
                    mean=np.zeros(cov.shape[0]), cov=cov, size=n_scen
                )
                draws = pca.inverse_transform(sampled)

            night_mask = member.max(axis=0) <= _EPS
            draws = np.clip(draws, 0.0, ac_capacity_mw)
            draws[:, night_mask] = 0.0

            internals[(season, cluster_id)] = {
                "pca": pca,
                "scores": sampled,
                # The EMITTED profile, after clipping and night masking, at the
                # plant's true nameplate. The price sampler conditions on this
                # rather than on `sampled`: inverter clipping is applied after
                # the draw, so at a plant with a high DC:AC ratio the latent
                # score keeps varying while the profile the optimisation
                # actually sees is pinned flat at midday. Conditioning on the
                # score would then correlate prices with a generation signal
                # that does not exist in the emitted file.
                "draws": draws.copy(),
                "member_dates": [
                    pd.Timestamp(d).date()
                    for d in block.index.get_level_values("Date")[labels == cluster_id]
                ],
            }

            for sid in range(1, n_scen + 1):
                row = {
                    "Season": season,
                    "Cluster": cluster_id,
                    "Scenario_ID": sid,
                    "Cluster_Prob": info["probs"][cluster_id],
                }
                for h in range(24):
                    row[f"Hour_{h}"] = round(float(draws[sid - 1, h] * scale), 6)
                rows.append(row)

    table = pd.DataFrame(rows)
    return (table, internals) if return_internals else table


# ---------------------------------------------------------------------------
# Step 7 - price table on the same clusters
# ---------------------------------------------------------------------------
def build_price_table(price_df, day_assignments, clusters, balancing_cfg,
                      spread_scale, market, floor, fx_rate=1.0):
    """
    Averages hourly prices within each (season, cluster) and emits the
    Season / Cluster / Price_Type / Hour_0..23 table src/loader.py expects.

    `price_df` must be indexed by local standard time and contain at least a
    `da` column; CAISO additionally carries reg_up / reg_dn, NYISO reg_cap.

    lambda_UP / lambda_DW conventions
    ---------------------------------
    native (CAISO)  UP = DA + RU_price,  DW = DA - RD_price
        The plant is paid the energy price plus the regulation-up capacity
        price for standing ready to inject, and forgoes the regulation-down
        price when absorbing. This is the opportunity-cost form consistent
        with the model's revenue terms.

    ratio_plus_regulation (NYISO)  UP = DA + k_up*RegCap, DW = DA - k_dw*RegCap
        NYISO clears ONE symmetric regulation-capacity price, so the up and
        down legs are necessarily derived rather than observed. k_up = k_dw = 1
        makes the spread symmetric around the energy price.

    ratio (DE)  UP = up_over_da * DA,  DW = dw_over_da * DA
        Germany publishes aFRR energy prices through regelleistung.net rather
        than through any keyless endpoint, so the DE legs are scaled from the
        day-ahead price. The default multipliers reproduce the ones already
        embedded in data/market_prices.csv. Replace with metered aFRR prices
        when available - see MANUAL_DATA.md.

    `spread_scale` widens the up/down spread in future years to reflect
    steeper net-load ramps and reduced thermal headroom.

    `fx_rate` converts the market's native currency into the target currency
    of the objective function. It is applied LAST, after all three legs are
    formed and after the floor is applied, so the price cap is enforced in the
    market's own currency where it is actually defined.
    """
    df = price_df.copy()
    df["Date"] = df.index.normalize().date
    df["Hour"] = df.index.hour

    mapped = df["Date"].map(day_assignments)
    df = df[mapped.notna()].copy()
    mapped = mapped[mapped.notna()]
    df["Season"] = [m[0] for m in mapped]
    df["Cluster"] = [m[1] for m in mapped]

    # Leg construction lives in common.form_balancing_legs so that the
    # stochastic price path in price_scenarios.py uses byte-identical
    # arithmetic; see that function's docstring.
    d, up, dw = form_balancing_legs(
        df["da"],
        balancing_cfg,
        spread_scale,
        floor,
        reg_up=df["reg_up"] if "reg_up" in df else None,
        reg_dn=df["reg_dn"] if "reg_dn" in df else None,
        reg_cap=df["reg_cap"] if "reg_cap" in df else None,
    )

    df["D"] = d
    df["UP"] = up
    df["DW"] = dw

    rows = []
    for season in SEASONS:
        if season not in clusters:
            continue
        for cluster_id in sorted(clusters[season]["probs"]):
            block = df[(df["Season"] == season) & (df["Cluster"] == cluster_id)]
            for ptype in ("D", "UP", "DW"):
                row = {"Season": season, "Cluster": cluster_id, "Price_Type": ptype}
                if block.empty:
                    hourly = pd.Series(0.0, index=range(24))
                else:
                    hourly = block.groupby("Hour")[ptype].mean().reindex(range(24))
                    hourly = hourly.interpolate().bfill().ffill()
                for h in range(24):
                    row[f"Hour_{h}"] = round(float(hourly[h]) * fx_rate, 4)
                rows.append(row)

    return pd.DataFrame(rows)

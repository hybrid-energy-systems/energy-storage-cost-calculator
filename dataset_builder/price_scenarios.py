"""
Step 7b - stochastic within-cluster prices, correlated with the generation draw.

WHAT THIS ADDS OVER THE DETERMINISTIC PATH
------------------------------------------
scenarios.build_price_table() collapses every base-year day in a (season,
cluster) pair to one hourly mean. That mean is the right central value, but it
throws away the day-to-day price dispersion *inside* the cluster - which is
exactly the risk a storage investor is exposed to. This module keeps the same
central value and puts the dispersion back, as `n_scenarios_per_cluster` price
draws that pair one-for-one with the generation draws already emitted by
scenarios.generate_scenarios().

WHY NOT A SINGLE JOINT PCA OVER [PV | PRICE]
--------------------------------------------
The obvious construction - stack generation and price into one long vector and
fit one PCA - cannot be used here, because the two blocks are not observed on
the same days. Generation is projected from ELEVEN weather years (~4000 days),
whereas prices exist for the single base year only (365 days). A joint fit
would have to discard ten of the eleven weather years, and with them the
well-conditioned per-cluster covariance that the whole representative-day
construction rests on. At Solar Star it is worse than that: the low-yield
summer regime contains just 3 base-year days.

So the two blocks are fitted at the resolution each one actually supports:

    generation   PCA on all 11 weather years            (unchanged from v1)
    price        distribution CONDITIONAL on that PCA's
                 scores, estimated on the base year only

Formally, for each (season, cluster) with base-year days b = 1..n and each hour
of the day h:

    y_b,h = a_h + B_h x(g_b, h) + e_b,h                                (1)

where y_b,h stacks the raw market series for that day-hour (`da`, plus
`reg_up`/`reg_dn` for CAISO or `reg_cap` for NYISO), g_b is the day's
generation profile, and x(g, h) = [daily energy, output at hour h]. Scenario j,
whose emitted generation profile is g_j, then receives

    y_j,h = a_h + B_h x(g_j, h) + e*                                   (2)

with e* drawn from the empirical residuals {e_b} rather than from a fitted
Gaussian. That choice is deliberate: PV daily profiles are close to Gaussian,
electricity prices emphatically are not - they are spiky, fat-tailed and
occasionally negative, and a multivariate normal fitted to them produces
symmetric draws that understate both the negative-price hours and the evening
scarcity peaks. Resampling observed residual vectors keeps those shapes.

The B_h term is what carries the merit-order correlation: a scenario whose
profile is a high-output clear day gets, through the fitted slope, a deeper
midday price trough than a scenario in the same cluster whose profile is
overcast. That is the effect the deterministic table averages away.

WHY THE REGRESSORS ARE PROFILE FUNCTIONALS, NOT PCA SCORES
-----------------------------------------------------------
Conditioning on the leading principal-component scores of the generation draw
is the more obvious construction and was tried first. It fails, for a reason
worth recording. The scores explain within-cluster price variance perfectly
respectably - R^2 up to 0.52 at Solar Star - but they do so along directions
that at a heavily clipped plant have little to do with midday output: the
emitted profile is clipped to the AC nameplate AFTER the draw, so the latent
score keeps varying while the midday hours the optimisation actually receives
sit pinned flat at 579 MW. Prices conditioned on the score then correlate with
a generation signal that is not present in the emitted file, and the realised
correlation between the two tables collapses (measured: -0.52 observed in the
base year against +0.03 reproduced).

Equation (1) avoids this by construction: the regressors are functionals of the
SAME post-clipping, post-night-mask profile that is written to the generation
file. Both channels are lifted straight from the merit-order term of
prices.project_prices, so the within-cluster relationship is parameterised the
same way as the between-year one.

MEAN PRESERVATION
-----------------
The draws are re-centred so that the probability-weighted mean of the raw
market series reproduces the deterministic v1 table exactly (`mean_preserving`,
on by default). Without it, sampling noise across five draws would shift the
cluster mean by a few EUR/MWh and any v1-vs-v2 comparison would be measuring
that shift rather than the added dispersion. It mirrors the explicit
re-levelling already applied in prices.project_prices().

Note that the LEGS still differ slightly from v1 in the mean, and correctly so.
UP and DW are non-linear in the day-ahead price - through |D| in the German
ratio mode, and through the floor clip on DW - so the mean of the legs over
scenarios is not the leg formula applied to the mean price. v1 evaluates the
legs before averaging over days, v2 evaluates them per scenario; both are
internally consistent, and v2 is the one that also keeps UP > D > DW valid in
every individual scenario rather than only on average.

SMALL CLUSTERS
--------------
Equation (1) costs three parameters per hour, so a cluster with fewer than
`min_days_for_conditioning` base-year days is left unconditioned: its price
draws are a plain bootstrap of its observed days, carrying the right dispersion
but no correlation with the generation draw. That is the honest answer when the
evidence is thin - Solar Star's low-yield summer regime contains 3 base-year
days, and a slope fitted on 3 points is noise with a sign. The diagnostics
frame reports the day count, whether the cluster was conditioned and the fit
quality, so the degenerate cases are visible rather than buried.
"""

import numpy as np
import pandas as pd

from .common import SEASONS, form_balancing_legs, price_columns_for_mode

PRICE_TYPES = ("D", "UP", "DW")


# ---------------------------------------------------------------------------
# Daily pivots of the raw market series
# ---------------------------------------------------------------------------
def price_daily_matrices(price_df, columns):
    """
    Reshapes the hourly market frame into {column: DataFrame(date x 24)}.

    Only days with all 24 hours present are kept, and only dates present for
    EVERY requested column, so the stacked design matrix of equation (1) has no
    holes. Regulation series are zero-filled first, matching what the
    deterministic path does at leg-formation time; the day-ahead series is not,
    because a missing price is not a zero price.
    """
    mats = {}
    for col in columns:
        s = price_df[col]
        if col != "da":
            s = s.fillna(0.0)
        frame = pd.DataFrame(
            {
                "v": s.to_numpy(),
                "Date": price_df.index.normalize().date,
                "Hour": price_df.index.hour,
            }
        )
        wide = frame.pivot_table(index="Date", columns="Hour", values="v", aggfunc="mean")
        mats[col] = wide.reindex(columns=range(24)).dropna(how="any")

    common = None
    for wide in mats.values():
        idx = set(wide.index)
        common = idx if common is None else (common & idx)
    common = sorted(common or [])
    return {col: wide.loc[common] for col, wide in mats.items()}, common


# ---------------------------------------------------------------------------
# Conditional model, equation (1)
# ---------------------------------------------------------------------------
def _design(pv, hour):
    """
    Regressors for the price at one hour of day: [daily energy, that hour's
    output]. The same two columns serve every market series fitted at that
    hour; only the coefficients differ.

    Two channels, both taken straight from the merit-order term of the price
    projection, p2 = p1 - beta * dSigma * (g(t) - gbar) * |p1|:

      daily energy    how much solar the day carried overall, which stands in
                      for system-wide solar abundance and moves the whole day's
                      price level
      own-hour output the hour-specific depression that produces the midday
                      trough

    Deliberately NOT the leading PCA scores of the profile. Those explain
    within-cluster price variance well (R^2 up to 0.5 at Solar Star) but along
    directions that are close to orthogonal to midday output at a plant whose
    midday is clipped flat, so prices sampled from them end up uncorrelated
    with the generation the optimisation actually receives.
    """
    return np.column_stack([pv.sum(axis=1), pv[:, hour]])


def fit_conditional_price_model(pv, y, ridge_alpha, conditioned):
    """
    Ridge-fits one small regression per hour of day on the base-year days of a
    single cluster, jointly across the market series stacked in `y`.

    `pv` is (n_days x 24) of emitted-equivalent generation, `y` is
    (n_days x 24 * n_cols). With `conditioned` False the model collapses to the
    cluster mean and the residuals are the raw deviations from it.

    Regressors are standardised before the penalty is applied so that one
    shrinkage constant behaves the same way for daily energy (order 10^3 MWh)
    and hourly output (order 10^2 MW), then mapped back. Shrinkage matters:
    the smallest conditioned cluster here has 10 days against 3 parameters.
    """
    n = y.shape[0]
    n_cols = y.shape[1] // 24
    ybar = y.mean(axis=0)

    if not conditioned:
        return {"ybar": ybar, "coef": None, "x_mean": None,
                "resid": y - ybar, "conditioned": False, "r2": 0.0, "n": n}

    coef = np.zeros((24, 2, n_cols))
    x_mean = np.zeros((24, 2))
    fitted = np.tile(ybar, (n, 1))

    for h in range(24):
        x = _design(pv, h)
        xbar = x.mean(axis=0)
        xs = x.std(axis=0)
        xs[xs < 1e-12] = 1.0
        z = (x - xbar) / xs

        cols = [c * 24 + h for c in range(n_cols)]
        target = y[:, cols] - ybar[cols]
        gram = z.T @ z + ridge_alpha * np.eye(2)
        b_std = np.linalg.solve(gram, z.T @ target)          # (2 x n_cols)

        coef[h] = b_std / xs[:, None]
        x_mean[h] = xbar
        fitted[:, cols] = ybar[cols] + (x - xbar) @ coef[h]

    resid = y - fitted
    ss_tot = float(((y - ybar) ** 2).sum())
    ss_res = float((resid ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0

    return {"ybar": ybar, "coef": coef, "x_mean": x_mean, "resid": resid,
            "conditioned": True, "r2": r2, "n": n}


def shrink_to_nonnegative(draws, target_mean):
    """
    Enforces x >= 0 on a block of draws WITHOUT moving its column mean.

    Regulation capacity is a payment for standing ready, so CAISO's RU/RD and
    NYISO's NYCA Regulation Capacity are non-negative by market rule -- the
    observed 2025 minima are 0.14, 0.01 and 2.36 respectively, never below
    zero. The additive draw of equation (2) has no such guarantee, and a
    negative regulation price silently inverts the leg ordering: with
    UP = D + RU, a negative RU puts upward regulation BELOW the energy price,
    which is precisely the failure mode that Equation (1) of the paper was
    formulated as a spread to avoid on the German side.

    Clipping at zero would fix the ordering but lift the column mean, breaking
    mean preservation exactly where prices are lowest. Instead the deviations
    from the target mean are scaled by the largest alpha <= 1 that keeps every
    draw non-negative. The mean is then preserved exactly and only the
    dispersion of the affected hours is reduced, by the minimum amount needed.
    """
    target = np.maximum(target_mean, 0.0)
    dev = draws - target

    alpha = np.ones(draws.shape[1])
    worst = dev.min(axis=0)
    binding = worst < -target
    alpha[binding] = np.where(
        worst[binding] < -1e-12, target[binding] / -worst[binding], 0.0
    )
    return target + dev * alpha


def sample_conditional_prices(model, scenario_pv, n_scen, rng, mean_preserving=True):
    """
    Draws `n_scen` price vectors from equation (2).

    `scenario_pv` is (n_scen x 24) of the generation profiles actually emitted
    for this cluster, so draw j's price is conditioned on draw j's generation.

    The residual is resampled with replacement from the observed residual
    vectors as a WHOLE day-length block, never hour by hour: drawing hours
    independently would destroy the intraday autocorrelation and produce
    physically impossible sawtooth price days that a storage optimiser would
    happily arbitrage against.
    """
    ybar = model["ybar"]
    resid = model["resid"]
    n_cols = len(ybar) // 24

    out = np.tile(ybar, (n_scen, 1))
    if model["conditioned"] and scenario_pv is not None:
        pv = np.asarray(scenario_pv, dtype=float)
        for h in range(24):
            cols = [c * 24 + h for c in range(n_cols)]
            x = _design(pv, h) - model["x_mean"][h]
            out[:, cols] = out[:, cols] + x @ model["coef"][h]

    if len(resid):
        picks = rng.integers(0, len(resid), size=n_scen)
        out = out + resid[picks]

    if mean_preserving:
        out = out - out.mean(axis=0) + ybar
    return out


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def build_price_scenario_table(price_df, clusters, internals, balancing_cfg,
                               spread_scale, floor, ps_cfg, clustering_cfg,
                               base_year, fx_rate=1.0):
    """
    Emits Season / Cluster / Scenario_ID / Cluster_Prob / Price_Type / Hour_0..23
    plus a per-cluster diagnostics frame.

    `internals` is the second return value of scenarios.generate_scenarios(...,
    return_internals=True) for the SAME target year, so scenario j's price is
    conditioned on the very generation draw that carries scenario id j in the
    generation file. Pairing them by index is the whole point; feeding a price
    file built here against a generation file from a different run or a
    different seed would silently break the correlation.
    """
    n_scen = clustering_cfg["n_scenarios_per_cluster"]
    rng = np.random.default_rng(clustering_cfg["random_state"] + ps_cfg["seed_offset"])

    columns = price_columns_for_mode(balancing_cfg["mode"])
    mats, available = price_daily_matrices(price_df, columns)
    available = set(available)

    rows, diags = [], []
    for season in SEASONS:
        if season not in clusters:
            continue
        info = clusters[season]

        for cluster_id in sorted(info["probs"]):
            key = (season, cluster_id)
            internal = internals.get(key, {})

            # Base-year days assigned to this cluster, in a stable order.
            dates = [
                d for d in internal.get("member_dates", [])
                if d.year == base_year and d in available
            ]
            dates = sorted(set(dates))

            if dates:
                y = np.hstack([mats[c].loc[dates].to_numpy() for c in columns])
                pv = info["profiles"].loc[
                    [(pd.Timestamp(d), season) for d in dates]
                ].to_numpy()

                conditioned = (
                    ps_cfg["conditioning"] == "hourwise"
                    and len(dates) >= ps_cfg["min_days_for_conditioning"]
                    and internal.get("draws") is not None
                )
                model = fit_conditional_price_model(
                    pv, y, ps_cfg["ridge_alpha"], conditioned
                )
                draws = sample_conditional_prices(
                    model, internal.get("draws"), n_scen, rng,
                    mean_preserving=ps_cfg["mean_preserving"],
                )
            else:
                # No usable base-year day in this cluster: fall back to the
                # deterministic behaviour rather than inventing a distribution.
                # Emitting a flat zero row here would be far worse than being
                # honestly degenerate, so reuse the whole-market hourly mean.
                y = np.hstack(
                    [mats[c].to_numpy().mean(axis=0)[None, :] for c in columns]
                )
                draws = np.tile(y, (n_scen, 1))
                model = {"conditioned": False, "r2": float("nan"), "n": 0,
                         "ybar": y[0]}

            # Split the stacked draw back into its market series and form the
            # legs per scenario, so UP > D > DW holds in every scenario.
            parts = {c: draws[:, i * 24:(i + 1) * 24] for i, c in enumerate(columns)}

            # Regulation capacity cannot be negative; the day-ahead price can.
            for i, c in enumerate(columns):
                if c == "da":
                    continue
                ref = (model["ybar"][i * 24:(i + 1) * 24]
                       if ps_cfg["mean_preserving"] else parts[c].mean(axis=0))
                parts[c] = shrink_to_nonnegative(parts[c], ref)

            da = np.clip(parts["da"], floor, None)      # mirrors project_prices
            d, up, dw = form_balancing_legs(
                da, balancing_cfg, spread_scale, floor,
                reg_up=parts.get("reg_up"),
                reg_dn=parts.get("reg_dn"),
                reg_cap=parts.get("reg_cap"),
            )

            for sid in range(1, n_scen + 1):
                for ptype, arr in zip(PRICE_TYPES, (d, up, dw)):
                    row = {
                        "Season": season,
                        "Cluster": cluster_id,
                        "Scenario_ID": sid,
                        "Cluster_Prob": info["probs"][cluster_id],
                        "Price_Type": ptype,
                    }
                    for h in range(24):
                        row[f"Hour_{h}"] = round(float(arr[sid - 1, h] * fx_rate), 4)
                    rows.append(row)

            diags.append({
                "Season": season,
                "Cluster": cluster_id,
                "Base_Year_Days": model.get("n", len(dates)),
                "Conditioned": bool(model["conditioned"]),
                "Conditional_R2": round(float(model["r2"]), 4),
                "DA_Std_EURMWh": round(float(np.std(parts["da"] * fx_rate)), 3),
            })

    return pd.DataFrame(rows), pd.DataFrame(diags)

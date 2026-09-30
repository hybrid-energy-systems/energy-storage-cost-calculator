# Dataset construction method

This document describes, step by step, how `data/dataset_v1/` is produced: what
is **observed**, what is **modelled**, what is **assumed**, and which published
method each step follows.

The dataset covers four real utility-scale PV plants:

| Region | Site | Control area / market | AC | Mount |
|---|---|---|---|---|
| DE | Solarpark Weesow-Willmersdorf (Brandenburg) | **50Hertz** | 150 MW | fixed, 20° |
| DE | Solarpark Schornhof (Bavaria) | **TenneT** | 100 MW | fixed, 22° |
| US | Solar Star I+II (Kern County, CA) | **CAISO**, node `TH_SP15_GEN-APND` | 579 MW | single-axis |
| US | Cider Solar Farm (Genesee County, NY) | **NYISO**, zone `GENESE` (Zone B) | 500 MW | single-axis |

German and US outputs are written to separate trees (`data/dataset_v1/DE/` and
`.../US/`) and are never mixed: they are denominated in different currencies,
sit in differently designed balancing markets, and their price projections use
different scenario anchors.

---

## What is observed and what is not

Being explicit about this matters more than any other part of the method.

| Quantity | Status |
|---|---|
| Hourly irradiance & temperature 2015–2025 | **Observed** (ERA5 reanalysis) |
| Plant AC output 2015–2025 | **Modelled** from observed weather + published plant design |
| 2025 day-ahead prices (DE-LU, CAISO SP15, NYISO GENESE) | **Observed** (market settlement data) |
| 2025 CAISO Reg Up / Reg Down prices | **Observed** |
| 2025 NYISO regulation capacity price | **Observed** |
| 2025 German aFRR up/down energy prices | **Not observed** — derived (see Step 5d) |
| 2030 / 2040 / 2050 generation | **Constructed** — observed weather + deterministic degradation |
| 2030 / 2040 / 2050 prices | **Constructed** — observed 2025 prices + parametric transformation |

No future-year number in this dataset is a measurement. Every coefficient used
to construct one lives in `config/projection.yaml` and can be changed and
re-run without touching code.

---

## Step 0 — Time base

All series are indexed by **local standard time** (never daylight time):
CET = UTC+1, PST = UTC−8, EST = UTC−5.

Reason: the model's scenario format is 24 columns `Hour_0 … Hour_23` per day.
That format cannot represent the 23-hour and 25-hour days created by DST
transitions. If DST is kept, those two days are silently malformed and, worse,
generation and prices drift one hour apart for roughly half the year.
Converting both sides to local standard time makes every day exactly 24 hours
and keeps generation and prices aligned hour-for-hour.

NYISO publishes timestamps in local clock time with an explicit `EST`/`EDT`
column, which is used to convert correctly rather than guessing.

> **Implementation note.** pvlib interprets a timezone-naive index as UTC. The
> solar-position call therefore converts back to UTC first. Skipping this
> rotates the modelled sun by the site's UTC offset — an 8-hour error in
> California, which puts solar noon near sunrise and roughly halves modelled
> yield. This was caught during the build by validating annual yield against
> the operator's published figure.

---

## Step 1 — Weather (observed)

**Source:** Open-Meteo ERA5 archive, `https://archive-api.open-meteo.com/v1/archive`
No API key. Licence CC-BY-4.0. Variables retrieved hourly, 2015-01-01 → 2025-12-31:
`shortwave_radiation` (GHI), `direct_normal_irradiance` (DNI),
`diffuse_radiation` (DHI), `temperature_2m`, `wind_speed_10m`.

**Why a reanalysis rather than metered TSO/ISO generation:**

1. *Comparability.* The same instrument is applied to all four plants. Metered
   aggregates would reflect four different metering and reporting conventions.
2. *Separation of weather from fleet growth.* Aggregate metered PV output
   conflates "how sunny was it" with "how much PV was installed". That
   confound is what makes year-indexed extrapolation invalid.
3. *It works for a plant that does not yet exist.* Cider Solar Farm is under
   construction and has no metered history.

**Caveat.** ERA5 is ~25–30 km resolution. It represents a grid cell, not the
array. It is known to be biased in persistent-fog and complex-terrain
locations. For site-specific bankable yield you would use NSRDB (US, 4 km) or a
measured ground station; for scenario-shape generation at this scale the ERA5
bias is acceptable and is quantified in Step 2's validation.

**References**
- Hersbach, H. et al. (2020). *The ERA5 global reanalysis.* Quarterly Journal
  of the Royal Meteorological Society, 146(730), 1999–2049.
- Zippenfenig, P. (2023). *Open-Meteo.com Weather API.* Zenodo. CC-BY-4.0.

---

## Step 2 — Plant model (modelled)

Implemented with **pvlib-python**; chain in `generation.py::simulate_plant`:

1. **Solar position** — NREL SPA algorithm, evaluated at the interval midpoint
   (Open-Meteo reports hour-means labelled at the interval start).
2. **Transposition to plane-of-array** — **Hay–Davies** model.
   Perez is more accurate given *measured* DNI/DHI, but in a reanalysis the
   beam/diffuse split is itself modelled, and Perez's circumsolar and horizon-
   brightening terms then amplify that modelling error. Hay–Davies is the more
   defensible choice at ERA5 resolution; the annual-yield difference is < 1%.
3. **Tracking** — for the two US plants, pvlib's single-axis routine with
   backtracking (`gcr` per site). German plants are fixed-tilt.
4. **Cell temperature** — Sandia Array Performance Model, `open_rack_glass_glass`
   parameters.
5. **DC power** — PVWatts model, `gamma_pdc = −0.0035 /K`.
6. **System losses** — 14%, the NREL PVWatts v5 default stack (soiling, wiring,
   mismatch, connections, LID, nameplate tolerance, availability).
7. **Inverter** — PVWatts inverter at 96% nominal efficiency, **clipped at the
   AC nameplate**. This is what makes the DC:AC ratio matter and produces the
   flat-topped midday summer profiles that dominate the high-output clusters.

### Validation against reality

| Site | Modelled annual yield (mean 2015–2025) | Published / expected | Modelled CF |
|---|---|---|---|
| Weesow-Willmersdorf | ~198 GWh | ~180 GWh (operator) | 15.1% |
| Schornhof | ~138 GWh | — | 15.9% |
| Solar Star | ~1,570 GWh | ~1,660 GWh (EIA-923) | 31.0% |

Both validated sites land within ~10% of reported generation, and Schornhof
(Bavaria) correctly out-yields Weesow (Brandenburg), which is the right sign
for a north–south German comparison. Treat the remaining gap as the ERA5 +
design-assumption error bar; it is a level bias, and it largely cancels in the
shape-normalised clustering of Step 4.

**References**
- Holmgren, W., Hansen, C. & Mikofski, M. (2018). *pvlib python: a python
  package for modeling solar energy systems.* Journal of Open Source Software,
  3(29), 884.
- Hay, J.E. & Davies, J.A. (1980). *Calculation of the solar radiation incident
  on an inclined surface.* Proc. First Canadian Solar Radiation Data Workshop.
- King, D.L., Boyson, W.E. & Kratochvil, J.A. (2004). *Photovoltaic Array
  Performance Model.* Sandia National Laboratories, SAND2004-3535.
- Dobos, A.P. (2014). *PVWatts Version 5 Manual.* NREL/TP-6A20-62641.
- Lorenzo, E., Narvarte, L. & Muñoz, J. (2011). *Tracking and back-tracking.*
  Progress in Photovoltaics, 19(6), 747–753.

---

## Step 3 — Projection of generation to 2030 / 2040 / 2050 (constructed)

A specific plant's future output is **not** a forecast of a growing fleet. Its
nameplate is fixed. Three deterministic factors are applied to each of the 11
observed weather years:

```
P_target(t) = P_weather(t) · (1 − d)^(Y − COD) · climate(Y) · repowering(Y)
```

| Factor | Default | Basis |
|---|---|---|
| `d` degradation | 0.5 %/yr | Jordan & Kurtz (2013) median for c-Si; NREL PVWatts default |
| `climate(Y)` | 0.995–1.010 | CMIP6 multi-model mean surface-shortwave trend; a ~1% effect, included for completeness |
| `repowering(Y)` | 1.0 | off by default; set it to model a mid-life rebuild |

The result keeps **all 11 weather years**. Each target year is therefore
represented by ~4,000 daily profiles — "what this plant would produce in 2040
if 2040's weather were each of the observed years in turn". That ensemble is
what the clustering in Step 4 consumes, and it is why the per-cluster PCA
covariance in Step 6 is well-conditioned.

### Why this replaces year-as-a-feature extrapolation

The project's existing `scenario_generation.ipynb` trains LightGBM with `Year`
as a feature and predicts 2030/2040/2050. **A gradient-boosted tree cannot
extrapolate.** Every split on `Year` saturates at the last training year, so a
2050 prediction is numerically identical to the 2024 leaf value. The apparent
growth trend is not in the output. The method above makes the projection
explicit and auditable instead.

**Reference**
- Jordan, D.C. & Kurtz, S.R. (2013). *Photovoltaic degradation rates — an
  analytical review.* Progress in Photovoltaics, 21(1), 12–29.

---

## Step 4 — Representative days and the day → cluster mapping

Per site and target year, in `scenarios.py`:

1. Pivot the hourly profile to one row per day × 24 hourly columns.
2. Split by season. Seasons use **astronomical** boundaries, matching the
   project's existing notebook so results stay comparable.
3. **Shape-normalise** each day by its own daily maximum, then standardise.
   Clustering on raw magnitude merely sorts days by how sunny they were;
   normalising first lets the clusters separate *regimes* — clear-sky,
   overcast, intermittent — which is what the storage dispatch actually
   responds to.
4. **k-means**, k = 3 per season (`n_init=10`, fixed seed).
5. **Deterministic relabelling**: cluster 0 is always the lowest-yield regime,
   cluster 2 the highest. Raw k-means label order is arbitrary, so without this
   "cluster 1" means something different in every season, site and year, and
   the output tables cannot be compared or read.
6. `Cluster_Prob` = share of days in that cluster **within its season**. This
   is the convention `src/loader.py` expects (it then divides by 5 × 4).

**Output:** `mapping/day_cluster_map_<site>_<year>.csv`, one row per calendar
day with `Date, Weather_Year, Season, Cluster, Cluster_Prob, Daily_Energy_MWh,
Peak_MW`. This is the auditable link between the raw weather record and the 12
representative days the optimisation actually sees — you can always ask "which
real days does this scenario stand for?"

**References**
- Kotzur, L. et al. (2018). *Impact of different time series aggregation
  methods on optimal energy system design.* Renewable Energy, 117, 474–487.
- Teichgraeber, H. & Brandt, A.R. (2019). *Clustering methods to find
  representative periods for the optimization of energy systems.* Applied
  Energy, 239, 1283–1293.
- Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python.*
  JMLR, 12, 2825–2830.

---

## Step 5 — Observed 2025 prices

### 5a. Germany — DE-LU day-ahead
**Source:** `https://api.energy-charts.info/price?bzn=DE-LU` (Fraunhofer ISE,
CC-BY-4.0, republishing Bundesnetzagentur SMARD / EPEX SPOT day-ahead auction
results). No key.

From 1 October 2025 the German day-ahead auction settles on 15-minute MTUs;
sub-hourly values are averaged to hourly so the whole year is on one
resolution.

### 5b. CAISO — DAM LMP + native Reg Up / Reg Down
**Source:** CAISO OASIS `SingleZip`, no key, 31-day query cap, ~1 request/5 s throttle.
- `PRC_LMP`, `market_run_id=DAM`, `node=TH_SP15_GEN-APND`, `LMP_TYPE=LMP`
- `PRC_AS`, `market_run_id=DAM`, `anc_region=AS_SP26`, `ANC_TYPE ∈ {RU, RD}`

CAISO is the only one of the three markets with **native, separately cleared
Regulation Up and Regulation Down** products, so its `UP`/`DW` legs are
observed rather than derived. This is the main reason CAISO was chosen as the
first US market.

### 5c. NYISO — zonal DAM LBMP + regulation capacity
**Source:** NYISO MIS public CSV archive, no key, monthly zips:
- `http://mis.nyiso.com/public/csv/damlbmp/YYYYMM01damlbmp_zone_csv.zip`
- `http://mis.nyiso.com/public/csv/damasp/YYYYMM01damasp_csv.zip`

NYISO clears **one symmetric** product (NYCA Regulation Capacity), so the up
and down legs must be derived:

```
UP = DA + k_up · RegCap        DW = DA − k_dw · RegCap        (k_up = k_dw = 1)
```

### 5d. Germany — balancing legs are derived, not observed
German aFRR activation energy prices are published by regelleistung.net and
netztransparenz.de, **neither of which exposes a keyless endpoint**; ENTSO-E
Transparency requires a token issued by email. So the German `UP`/`DW` legs are
derived from the day-ahead price:

```
UP = DA + (r_up − 1) · s · |DA|        DW = DA − (1 − r_dw) · s · |DA|
```

with `r_up = 1.756`, `r_dw = 0.350` — **the same ratios already embedded in the
project's existing `data/market_prices.csv`**, so earlier runs stay comparable.

> **This is a spread, not a multiplier — and that is a deliberate fix.**
> The existing file applies `UP = 1.756 · D` and `DW = 0.35 · D`. For a
> *negative* day-ahead price that inverts the economics: at D = −50,
> `1.756 · D = −87.8` and `0.35 · D = −17.5`, i.e. up-regulation becomes
> worse-paid than energy and down-regulation better. Germany had hundreds of
> negative-price hours in 2025, so this is not a corner case. Formulating the
> legs as a spread around `DA` guarantees `UP > D > DW` at every hour — the
> build verifies this and reports **0 violations in 2,304 checked values**.

**To replace the derived German legs with metered data:** see `MANUAL_DATA.md`.

**References**
- ENTSO-E (2017). *Guideline on Electricity Balancing*, Commission Regulation
  (EU) 2017/2195.
- CAISO. *Business Practice Manual for Market Operations* (ancillary-service
  co-optimisation and clearing).
- NYISO. *Ancillary Services Manual*.

---

## Step 6 — Price projection to 2030 / 2040 / 2050 (constructed)

Two independent, separately switchable transformations of the observed 2025
series, in `prices.py::project_prices`.

### Step 1 — level

```
p₁(t) = p₂₀₂₅(t) · level_factor[Y] / level_factor[2025]
```

| Market | 2030 | 2040 | 2050 | Rationale |
|---|---|---|---|---|
| DE | 0.92 | 0.85 | 0.80 | falling real wholesale price as RES share rises, partly offset by the ETS CO₂ path (BMWK *Langfristszenarien*, Ariadne) |
| CAISO | 0.95 | 0.92 | 0.90 | heavy solar + storage build suppresses the mean |
| NYISO | 1.00 | 1.05 | 1.05 | CLCPA-driven electrification adds load faster than NY adds zero-marginal-cost supply |

### Step 2 — shape (merit-order effect)

```
p₂(t) = p₁(t) − β · Δshare · (pv(t) − mean(pv)) · |mean(p₁)|
```

where `Δshare` is the growth in solar's share of annual generation between 2025
and the target year, and `pv(t)` is the plant's own normalised output. Hours
with above-average solar are pushed down; hours with none are lifted. The
series is then re-levelled so the annual mean still matches Step 1, and floored
at the market price cap (−500 €/MWh; −150 $/MWh).

`β = 2.5` (`merit_order_slope`) roughly reproduces the deepening of the German
midday trough observed between 2019 and 2024 as PV share rose from ~9% to ~14%.

**Realised effect** (Weesow, cluster-averaged day-ahead, €/MWh):

| Year | all-hour | midday (10–14) | evening (18–21) |
|---|---|---|---|
| 2025 | 89.9 | 53.0 | 127.3 |
| 2030 | 82.8 | 43.9 | 119.4 |
| 2040 | 76.5 | 37.5 | 111.7 |
| 2050 | 72.0 | 34.7 | 105.4 |

Midday falls 35% by 2050 while the evening peak falls 17% — the intended
relative widening. Note the *absolute* midday-to-evening spread stays near
70–75 €/MWh, because the level decline offsets the shape change. Storage
arbitrage value scales with the absolute spread, so **do not expect this
parameterisation on its own to make 2050 storage look dramatically more
valuable than 2025**. If you want to test a world where it does, raise
`merit_order_slope` or flatten `level_factor` and re-run.

### Balancing spread scaling

The up/down spread is widened by `spread_scaling` (1.00 / 1.15 / 1.35 / 1.50
for 2025/2030/2040/2050) to reflect steeper net-load ramps and reduced thermal
headroom. For DE this scales the *spread* only, never the energy-price level.

**References**
- Sensfuß, F., Ragwitz, M. & Genoese, M. (2008). *The merit-order effect.*
  Energy Policy, 36(8), 3086–3094.
- Hirth, L. (2013). *The market value of variable renewables.* Energy
  Economics, 38, 218–236.
- Mills, A. & Wiser, R. (2012). *Changes in the Economic Value of Variable
  Generation at High Penetration Levels.* LBNL-5445E.
- Gagnon, P. et al. *Cambium Scenario Documentation.* NREL. (US future hourly
  prices, if you later want to anchor to modelled rather than parametric paths.)

---

## Step 7 — Scenario sampling and output tables

### Scenarios (`scenarios/scenarios_<site>_<year>_<variant>.csv`)

Per (season, cluster): fit PCA (≤ 5 components) on the cluster's unnormalised
daily profiles, draw `n = 5` samples from a multivariate normal with the
empirical covariance of the PCA scores, inverse-transform back to 24-hour
profiles, clip to [0, nameplate].

**Night masking is derived from the data**, not hard-coded. The original
notebook forced hours ≤ 4 and ≥ 22 to zero. That rule cannot be simultaneously
correct at 52°N in Brandenburg and 34°N in the Mojave. Here, an hour is zeroed
if no day in that cluster ever produced in it — self-calibrating at any
latitude and season.

Format matches `src/loader.py::load_and_process_scenario_data` exactly:
`Season, Cluster, Scenario_ID, Cluster_Prob, Hour_0…Hour_23`, 4 × 3 × 5 = 60 rows.

Two variants are written:
- `_actual` — the plant at true nameplate (100–579 MW)
- `_scaled` — linearly rescaled to `reference_plant_mw` (default 80 MW), so the
  four sites are directly comparable and the existing capacity bounds in
  `config.yaml` stay meaningful

### Step 7b — Currency conversion

`src/model.py` maximises `revenue - total_cost` in one objective, against a
EUR-denominated technology database. US prices are therefore converted to EUR
before being written, at **USD → EUR = 0.88700** — the mean of the 256 ECB euro
reference rates published during calendar 2025 (via `api.frankfurter.dev`).

The conversion is applied **last**, after all three price legs are formed and
after the market's price floor is enforced, so the floor (−500 €/MWh,
−150 $/MWh) is applied in the currency in which it is actually defined.

The same rate is used for 2030/2040/2050. Holding the real exchange rate
constant is deliberate: no defensible long-run FX forecast exists, and
projecting one would add variance that has nothing to do with energy-system
economics. It is an assumption, declared in `projection.yaml` and recorded per
site in `provenance.json`.

**Source:** European Central Bank euro foreign exchange reference rates
(published each TARGET business day at 16:00 CET).

### Prices (`prices/prices_<site>_<year>.csv`)

Observed (or projected) hourly prices are averaged **within each (season,
cluster)** using the day → cluster mapping from Step 4. Format:
`Season, Cluster, Price_Type ∈ {D, UP, DW}, Hour_0…Hour_23`, 4 × 3 × 3 = 36 rows.

> This is the step the project's previous static `market_prices.csv` did not
> do. A cluster is a *weather regime*: the price profile on a clear summer day
> is not the price profile on an overcast one. Averaging prices within cluster
> preserves the generation–price correlation, which is precisely the
> correlation a storage arbitrage model earns its revenue from. A price table
> that is constant across clusters throws that signal away.
>
> Because price files are built per site, each carries its own cluster
> definitions — the two German plants share the DE-LU market but have
> different cluster days, so their price tables legitimately differ.

**References**
- Kaut, M. & Wallace, S.W. (2007). *Evaluation of scenario-generation methods
  for stochastic programming.* Pacific Journal of Optimization, 3(2), 257–271.
- Høyland, K. & Wallace, S.W. (2001). *Generating scenario trees for multistage
  decision problems.* Management Science, 47(2), 295–307.
- Jolliffe, I.T. & Cadima, J. (2016). *Principal component analysis: a review
  and recent developments.* Phil. Trans. R. Soc. A, 374(2065).

---

## Known limitations

1. **ERA5 resolution.** ~25–30 km. A level bias of up to ~10% against metered
   output remains; it largely cancels in shape-normalised clustering but does
   affect absolute energy values.
2. **German balancing legs are derived**, not metered (Step 5d).
3. **Cluster-averaged prices suppress negative-price counts.** Averaging within
   a cluster-hour washes out individual negative hours, so the tables show far
   fewer negative cells than the underlying 8,760-hour series. If negative-price
   exposure is central to your question, work from
   `hourly/<site>_hourly_ac_mw_*.csv` plus the cached hourly price series
   instead of the aggregated tables.
4. **Only 5 scenarios per cluster.** Sampled cluster-mean energy deviates from
   the observed cluster mean by roughly 10–20% through sampling noise alone.
   Raise `n_scenarios_per_cluster` if that matters — but note `src/loader.py`
   hard-codes the divisor `(5 * 4)`, so it must be changed in step with it.
5. **Future prices are parametric, not modelled.** They are an internally
   consistent transformation of 2025, not the output of a market model. For a
   thesis defence, anchoring to NREL Cambium (US) and BMWK Langfristszenarien
   (DE) would be stronger; `MANUAL_DATA.md` describes where to drop those in.
6. **Two site design parameters are assumptions** (tilt for the German plants,
   GCR for the US plants) and Cider Solar Farm's DC capacity is inferred from
   an assumed 1.30 DC:AC ratio. All are flagged in `config/sites.yaml`.

---

## Appendix — data-source traps found while building this

Four bugs surfaced during the build that produced *plausible-looking but wrong*
output. They are recorded because anyone re-implementing against these APIs
will hit them, and none of them announces itself.

1. **pvlib treats a naive index as UTC.** Passing local-standard timestamps
   rotates the modelled sun by the UTC offset. Germany looked fine (1-hour
   error, yield within 10% of reported); California's yield came out at 734
   GWh against ~1,660 GWh actual. Caught only by validating against the
   operator's published generation — which is why Step 2 has a validation
   table.

2. **CAISO OASIS silently returns an error document inside an HTTP 200 zip**
   when throttled. The first build lost May, July, August and October 2025 —
   precisely the high-price summer — leaving an annual mean of $32.30 and a
   maximum of $90.53 instead of $112.59. A partial year is more dangerous than
   a failed one, so `_assert_year_complete()` now refuses anything under 8,600
   hours.

3. **OASIS's 31-day cap counts *operating* days.** Querying a 31-day month with
   a fixed UTC−8 window starts at 01:00 local during Pacific daylight time and
   therefore touches 32 operating days, which OASIS rejects. This is why only
   the 31-day DST months failed while January, March and December succeeded.
   Query windows are now built in `America/Los_Angeles`, not in fixed standard
   time.

4. **CAISO's AS market is nested.** `AS_SP26` alone clears at 0 in most hours;
   the value sits in the system-wide `AS_CAISO_EXP` shadow price. Taking the
   regional price by itself gave Reg Up a mean of $0.00 — making the whole
   reason for choosing CAISO (native up/down products) worthless. The price a
   SP15 resource actually sees is the **sum** over every nested region it sits
   inside: `AS_CAISO_EXP + AS_SP26_EXP + AS_SP26`, which yields a realistic
   $2.35 Reg Up / $4.98 Reg Down mean.

Also note that the two NYISO feeds disagree with each other: `damasp` carries
an explicit `EST`/`EDT` column, `damlbmp` does not, so the latter needs DST
inference from row order.

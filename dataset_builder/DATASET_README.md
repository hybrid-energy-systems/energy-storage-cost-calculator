# dataset_v1 — four PV plants, two countries, four market years

Describes the contents of `data/dataset_v1/`, produced by `dataset_builder/`.
See `METHODS.md` for the full method and sources, `MANUAL_DATA.md` for optional
upgrades.

German and US data are kept in separate trees and should not be pooled:
different currencies, different balancing-market designs, different scenario
anchors.

## Sites

| Dir | Site | Control area / market | AC | Modelled CF |
|---|---|---|---|---|
| `DE/` | Solarpark Weesow-Willmersdorf (Brandenburg) | **50Hertz** | 150 MW | 15.0% |
| `DE/` | Solarpark Schornhof (Bavaria) | **TenneT** | 100 MW | 15.8% |
| `US/` | Solar Star I+II (Kern County, CA) | **CAISO**, `TH_SP15_GEN-APND` | 579 MW | 31.7% |
| `US/` | Cider Solar Farm (Genesee County, NY) | **NYISO**, zone `GENESE` | 500 MW | 21.1% |

## Layout

```
data/dataset_v1/
├── DE/ , US/
│   ├── scenarios/  scenarios_<site>_<year>_{actual,scaled}.csv  -> paths.scenario_data
│   ├── prices/     prices_<site>_<year>.csv                     -> paths.price_data
│   ├── mapping/    day_cluster_map_<site>_<year>.csv            (audit trail)
│   └── hourly/     <site>_hourly_ac_mw_2015_2025.csv            (raw 8760x11 profile)
└── provenance.json   what was built, from what, with which factors
```

- **`_scaled`** = rescaled to 80 MW AC so all four sites are comparable and the
  existing capacity bounds in `config.yaml` stay meaningful. **Start here.**
- **`_actual`** = true nameplate (100–579 MW). Using these requires raising the
  storage capacity bounds in `config.yaml` accordingly.
- Generation years: 2030 / 2040 / 2050. Price years: 2025 / 2030 / 2040 / 2050.

## Use it

```yaml
# config.yaml
paths:
  scenario_data: "data/dataset_v1/DE/scenarios/scenarios_DE_50HZ_weesow_2050_scaled.csv"
  price_data:    "data/dataset_v1/DE/prices/prices_DE_50HZ_weesow_2050.csv"
```

Always pair a scenario file with the price file for **the same site and year** —
the price table is aggregated over that site's own cluster days, so mixing
sites or years breaks the generation–price correlation the pairing exists to
preserve.

Verified: all 12 site/year combinations load through `src/loader.py` with the
correct shapes (288 `t_flat`, 5 scenarios, 1440 energy entries), the same
probability convention as the project's existing `50Hertz_2050 (1).csv`
(`sum(pi) = 24.0`), `UP >= D >= DW` at every hour, and no negative generation.

## `dataset_v2` — the same data with stochastic prices

`dataset_v1` gives every day in a (season, cluster) pair **one** price vector:
the hourly mean over that cluster's base-year days. `dataset_v2` replaces it
with five, one per generation scenario, each drawn from the distribution of
price *conditional on that scenario's own generation profile*. The dispersion
inside a weather regime is a real part of an investor's price risk, and the
deterministic table averages it away.

```bash
python -m dataset_builder.run_all --out-dir data/dataset_v2 --price-scenarios
```

or run `02_generate_price_scenarios.ipynb`, which builds it and then validates
it. Method and the rejected alternatives are documented in the module docstring
of `price_scenarios.py`; every coefficient sits under
`clustering.price_scenarios` in `config/projection.yaml`.

Same layout as above, with two differences:

| | `dataset_v1` | `dataset_v2` |
|---|---|---|
| price table key | `Season, Cluster, Price_Type` | `Season, Cluster, **Scenario_ID**, Cluster_Prob, Price_Type` |
| rows per price file | 36 | 180 |
| generation scenarios | 2030 / 2040 / 2050 | also 2025, so every price file has a partner |
| extra file | — | `prices/price_scenario_diagnostics_<site>_<year>.csv` |

Properties worth knowing before using it:

- **Generation scenarios are bit-identical to `dataset_v1`.** Prices are
  conditioned on the existing draws rather than re-sampled jointly with them,
  so capacity factors, annual yields and cluster probabilities do not move and
  a v1↔v2 comparison isolates the price effect alone.
- **The scenario mean reproduces the v1 price exactly** (to CSV rounding) for
  `D`. The `UP`/`DW` legs differ slightly at the German sites, and should: they
  are non-linear in the day-ahead price, so the mean of the legs is not the leg
  formula applied to the mean price. v2 evaluates them per scenario, which is
  what makes `UP > D > DW` hold in every individual scenario rather than only
  on average.
- **Pair by `Scenario_ID`.** Scenario *j* of the price file belongs with
  scenario *j* of the generation file for the same site and year. Crossing runs,
  years or sites silently destroys the correlation the construction exists to
  create.
- One cluster is left unconditioned — Solar Star's low-yield summer regime,
  which holds 3 base-year days. It keeps the right dispersion but carries no
  generation correlation; `Conditioned` in the diagnostics file flags it.

> **Not yet readable by the optimiser.** `src/loader.py` and `src/model.py` are
> unchanged and expect the v1 key: `lambdaD/UP/DW` are `Param(model.t)` and
> would need to become `Param(model.t, model.w)`, with `load_price_data`
> returning `(t_flat, scenario)` keys. `dataset_v1` remains the runnable set
> until that wiring is done.

### Combined wide files: `results_de_v2` / `results_usa_v2`

The `results_de` / `results_usa` file set, rebuilt from `dataset_v2`:

```bash
python -m dataset_builder.combine_stochastic --all
```

or `03_build_combined_stochastic.ipynb`, which builds and validates it.

`combine_to_usa_format.py` and `build_usa_multiyear.py` are **not modified** and
`results_de/` / `results_usa/` are **never written to** — the deterministic-price
files stay a standalone case study, reproducible by exactly the code that made
them. The notebook SHA-256 fingerprints them before building and asserts
afterwards that nothing was added, removed or changed.

Same 106-column schema, same 180 rows, same day-to-cluster mapping (byte-identical
— clusters are fitted on generation, which did not change). The `PV_Hour_*` and
probability columns are identical too. Only the 72 price columns differ: each
`Scenario_ID` now carries its own price vector instead of the five sharing the
cluster mean, which is the notebook's `dataset_3` shape rather than `dataset_2`.

**What that changes.** The mean price is unchanged, but the capture price falls,
because within a cluster

```
E[g·p] = E[g]·E[p] + Cov(g, p)
```

and one price per cluster can only carry the first term. The covariance is
negative — a high-output draw depresses its own midday price — so the
deterministic tables were overstating unstored solar revenue:

| site | 2030 | 2040 | 2050 |
|---|---|---|---|
| Weesow-Willmersdorf | −3.06 | −3.34 | −2.95 |
| Schornhof | −0.50 | −0.79 | −0.90 |
| Solar Star | −0.12 | −0.20 | −0.20 |
| Cider Solar Farm | −0.31 | −0.78 | −0.89 |

(change in capture price, EUR/MWh). The ordering tracks the within-cluster
generation–price correlation: strongest at Weesow, weakest at Solar Star where
inverter clipping leaves midday output nearly flat across draws.

## The day → cluster map

`mapping/day_cluster_map_<site>_<year>.csv` has one row per calendar day
(2015–2025) with `Date, Weather_Year, Season, Cluster, Cluster_Prob,
Daily_Energy_MWh, Peak_MW`. It is the audit trail from the raw weather record
to the 12 representative days the optimisation sees — use it to answer "which
real days does this scenario stand for?" and to re-aggregate any other hourly
series onto the same clusters.

Cluster 0 is always the lowest-yield regime within its season, cluster 2 the
highest. This ordering is enforced, so clusters are comparable across seasons,
sites and years.

## Currency

**All price files are in EUR/MWh, including the US ones.**

`src/model.py` maximises `revenue - total_cost` in a single objective, and the
technology database (Danish Energy Agency catalogue, `capex_meur` — in plain
EUR despite the name) is EUR-denominated. US prices therefore have to be
converted or the objective mixes currencies.

- Rate: **USD → EUR = 0.88700** (EUR/USD 1.1274), the mean of the 256 ECB euro
  reference rates published during calendar 2025.
- The **same rate is applied to every target year on purpose.** There is no
  defensible 2040 or 2050 FX forecast, so the real rate is held constant —
  standard practice in techno-economic studies, and it keeps the cross-country
  comparison about energy-system economics rather than an invented FX path.
- Set `prices.currency.enabled: false` in `config/projection.yaml` to emit
  native currency instead. If you do, do **not** run the US files against the
  EUR tech database.
- The cached hourly series in `dataset_builder/.cache/` stay in native
  currency; only the emitted price tables are converted. `provenance.json`
  records `native_currency`, `price_file_currency` and `fx_rate_applied` per
  site.

## Read before drawing conclusions

1. **German balancing spreads are derived, not observed**, and are roughly an
   order of magnitude wider than CAISO's real cleared regulation prices
   (~150 €/MWh vs ~10 $/MWh). DE and US results are **not comparable on
   balancing revenue** until this is replaced — see `MANUAL_DATA.md` §1.
   Day-ahead arbitrage comparisons are fine.
2. **No future-year number here is a measurement.** 2030/2040/2050 generation
   is observed weather plus deterministic degradation; future prices are a
   parametric transformation of observed 2025 prices. Every coefficient is in
   `config/projection.yaml`.
3. **Cluster averaging suppresses negative prices.** The underlying 2025 series
   has 976 negative hours at CAISO SP15 and 576 in DE-LU; the aggregated tables
   show far fewer, because averaging within a cluster-hour washes them out. For
   negative-price exposure, work from the hourly files.
4. **Absolute yield carries ~10% ERA5 bias.** Modelled 198 GWh vs ~180 GWh
   reported for Weesow; 1,572 GWh vs ~1,660 GWh for Solar Star.

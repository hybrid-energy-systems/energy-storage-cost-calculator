# Optional manual data drops

Everything in `data/dataset_v1/` is built from keyless sources, so the whole
dataset rebuilds with one command and no registration. Three upgrades require a
manual download; each is optional and each has a working default.

---

## 1. German aFRR energy prices (HIGH PRIORITY)

**Why this matters most.** The build reports these cluster-averaged up/down
spreads (`UP − DW`, averaged over all 288 t_flat):

| Site | Market | 2030 | 2040 | 2050 |
|---|---|---|---|---|
| Weesow / Schornhof | DE | **138** | **151** | **158** €/MWh |
| Solar Star | CAISO | 8.5 | 10.0 | 11.1 $/MWh |
| Cider | NYISO | 29.8 | 34.9 | 38.8 $/MWh |

The German spread is an order of magnitude larger than CAISO's. That is **not**
a real feature of the German balancing market — it is a direct consequence of
the `up_over_da = 1.756` / `dw_over_da = 0.350` ratios, which this build
inherited from the project's existing `data/market_prices.csv` so that earlier
results stay comparable. CAISO's figures come from actual cleared regulation
prices; the German ones do not.

**Consequence:** a cost-vs-revenue Pareto front built on the German files will
attribute far more revenue to balancing participation than one built on the US
files. The two regions are **not** comparable on balancing revenue until this
is replaced. They remain comparable on day-ahead arbitrage.

**How to fix it:**

1. Download aFRR (Sekundärregelleistung) **activation energy prices** for 2025:
   - <https://www.regelleistung.net/> → Data Center → Balancing energy prices, or
   - <https://www.netztransparenz.de/> → Regelenergie, or
   - ENTSO-E Transparency Platform (free token, issued by email) →
     *Balancing → Prices of Activated Balancing Energy*
2. Save as `dataset_builder/manual/de_afrr_2025.csv` with columns:
   `timestamp` (local standard time, CET/UTC+1), `up_eur_mwh`, `dw_eur_mwh`
3. In `config/projection.yaml`, set:
   ```yaml
   balancing:
     DE:
       mode: "file"
       path: "manual/de_afrr_2025.csv"
   ```
4. Add a `mode == "file"` branch to `scenarios.py::build_price_table` that
   joins on timestamp instead of scaling `da`. The function is already
   structured around a `mode` switch, so this is a single additional branch.

---

## 2. Modelled future prices (Cambium / Langfristszenarien)

The 2030/2040/2050 prices are currently a **parametric transformation** of
observed 2025 prices (METHODS.md Step 6), not the output of a market model. For
a thesis defence, anchoring to published modelled prices is stronger.

- **US:** NREL **Cambium** — hourly marginal energy cost by GEA region for
  2030/2040/2050 across scenarios. Free, requires a registration form.
  <https://scenarioviewer.nrel.gov/>
- **DE:** BMWK **Langfristszenarien** (langfristszenarien.de) or the **Ariadne**
  scenario reports — wholesale price trajectories, some with hourly resolution.

To use them, either (a) recalibrate `level_factor` and `merit_order_slope` in
`projection.yaml` so the parametric output reproduces the published annual mean
and midday depression, or (b) replace `project_prices()` with a direct read of
the modelled hourly series. Option (a) keeps the hourly shape anchored to a
real observed year, which is usually preferable.

---

## 3. Higher-resolution solar resource data

ERA5 (~25–30 km) carries a level bias of up to ~10% against metered output.
If site-accurate absolute yield matters:

- **US:** NREL **NSRDB** PSM v3 — 4 km, 30-minute, 1998–present. Free API key
  from <https://developer.nrel.gov/signup/>. Swap into `weather.py` behind the
  same interface (`ghi, dni, dhi, temp_air, wind_speed`).
- **DE:** DWD **CDC** ground stations, or the CAMS Radiation Service.

The clustering in Step 4 normalises by daily peak, so a pure level bias mostly
cancels in the scenario *shapes*. It does not cancel in absolute MWh, which is
what the optimisation's revenue terms use.

---

## Rebuilding after any change

```bash
python -m dataset_builder.run_all              # uses cached downloads
python -m dataset_builder.run_all --no-cache   # re-downloads everything
python -m dataset_builder.run_all --region DE  # one region only
```

Cached downloads live in `dataset_builder/.cache/` as gzipped CSVs. Delete the
relevant file to force a single source to refresh. Region-scoped runs merge
into `provenance.json` rather than overwriting it.

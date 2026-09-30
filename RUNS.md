# Campaign guide

How the results on this branch were produced, and how to reproduce or extend them.
The [README](README.md) documents the tool itself; this file documents the study.

1. [Running a campaign](#running-a-campaign)
2. [Scenario data](#scenario-data)
3. [Technology data](#technology-data)
4. [Configurations](#configurations)
5. [Results](#results)
6. [Reproducibility](#reproducibility)
7. [Known issues](#known-issues)

---

## Running a campaign

`experiment_runner.ipynb` still solves a single case interactively. Every result on
this branch, however, came from `run_pareto.py`, which takes the notebook's procedure
and parameterises the parts the notebook hardwired — site, target year, dataset,
technology data, hydrogen case and output location.

```bash
python run_pareto.py 50Hertz:2030 CAISO:2050 \
    --tech-data Vsa5 --config config_Vsa5_kin.yaml \
    --data-version v2 --h2-case both \
    --mip-gap 1e-3 --time-limit 1200 --steps 20 \
    --out-root pareto_runs_final_v2
```

| Flag | Meaning |
| :--- | :--- |
| `targets` | `Area:Year` pairs — `50Hertz`, `TenneT`, `CAISO`, `NYISO` × `2025/2030/2040/2050` |
| `--data-version` | `v1` (PV scenarios only) or `v2` (PV **and** price scenarios) |
| `--dataset-tag` | which build of the dataset to read; default `2030-2050_actual` |
| `--tech-data` | `Vsa2`, `Vsa4` or `Vsa5` technology workbook |
| `--config` | configuration file; the campaigns used `config_Vsa5_kin.yaml` |
| `--h2-case` | `both`, `tank` or `cavern` — restricts the hydrogen store before the model is built |
| `--no-storage` | zero every storage bound: the bare PV plant, used for the baselines |
| `--mip-gap`, `--time-limit` | solver tolerance and per-solve limit in seconds |
| `--steps` | number of ε points on the front |
| `--out-root` | folder under `data/` to write to |

> **Targets must come before the flags.** With a `store_true` flag present, argparse
> otherwise assigns them to the wrong argument. In zsh, also note that an unquoted
> `$VAR` holding a target list is *not* word-split — pass targets literally, or run
> the command through `sh`.

Each run writes `pareto_<AREA>_<YEAR>.csv`, the same as `.xlsx`, a figure, and a
`run_meta.json` recording its full provenance. A multi-run invocation also writes a
combined `pareto_all_runs.csv`.

---

## Scenario data

![Scenario inputs](docs/img/scenarios.png)

Left: the twelve representative days a vintage is reduced to, three per season, shape-
normalised before clustering so they separate operating regimes rather than sunny from
dull days. Right: the five price draws within one cluster against their
probability-weighted mean — the dispersion a deterministic price table cannot carry.

`dataset_builder/` generates the scenarios; `data/dataset_v1` and `data/dataset_v2`
hold its output; the model reads the *combined* files in `data/results_de(_v2)` and
`data/results_usa(_v2)`.

* **v1** — the five scenarios in a cluster vary PV only and share one price vector.
* **v2** — each scenario additionally carries its own day-ahead and balancing prices,
  drawn from a ridge model conditional on that scenario's own generation, with
  whole-day residual resampling. Mean-preserving, so averaging the draws returns the
  v1 price vector exactly.

Filenames are `<stem>_<tag>`, and `--dataset-tag` selects the build:

| Tag | Contents |
| :--- | :--- |
| `2030-2050_actual` | the three projected vintages (default) |
| `2025-2050_actual` | adds the observed 2025 base year |
| `2025_deterministic` | 2025 collapsed to a **single scenario** — 12 rows, `Scenario_Prob = 1` |

To rebuild, including the base year:

```bash
python -m dataset_builder.combine_stochastic --all --years 2025 2030 2040 2050
python make_deterministic_2025.py        # then collapse 2025 to one scenario
```

Each vintage is mapped to one complete non-leap calendar year so the inter-period
hydrogen balance has exactly 365 days: 2030←2021, 2040←2022, 2050←2023, 2025←2025.
The US observation record ends on 30 December 2025, so CAISO and NYISO are one day
short; `_pad_representative_year()` fills the missing day by repeating the preceding
one and refuses if more than three are missing.

**The deterministic case is not a like-for-like twin of the stochastic one.** The
model is two-stage: the day-ahead schedule `eD[t]` is committed before the outcome is
known, while the balancing deviations `eUP/eDW[t,w]` react to it. With one scenario
the plant has perfect foresight, schedules its own output exactly, and drives both
deviations to zero (verified). Imbalance cost disappears, storage loses its hedging
role, and profit is an upper bound.

---

## Technology data

The model does not read the cost workbooks directly. `build_tech_db_vsa2.py` reduces
each technology's size-resolved cost surface to a single row per technology and
vintage, averaged over **the capacity window the model can actually choose from** —
which depends on plant size, so the database is rebuilt per site:

```bash
python build_tech_db_vsa2.py 150 100 579 500      # one per plant, in MW
```

Above the last tabulated size the specific cost is held flat at the bound value, the
same convention the workbooks apply below their lower limit. Compressed H₂ tanks have
no tabulated withdrawal rate; it is set equal to the charge rate (symmetric,
conservative) rather than zero, which would silently forbid discharge whenever the
kinetic limit is enforced.

**`surface_parameter_tables_Vsa5.xlsx` is the current workbook** and the one behind
every result that should be quoted. Vsa2 and Vsa4 are kept only so the earlier campaigns
can be traced; pass `--tech-data Vsa5` unless you are deliberately reproducing an older
run.

| Workbook | Status | Contents |
| :--- | :--- | :--- |
| `surface_parameter_tables_Vsa2.xlsx` | superseded | Li-ion NMC/LFP, Na-S, Vanadium RFB, compressed H₂ tanks, AEC/PEMEC, PEMFC/SOFC/H₂ engine/H₂ turbine |
| `surface_parameter_tables_Vsa4.xlsx` | superseded | adds **Sodium-ion** and **Salt cavern**; revises Li-ion LFP |
| **`surface_parameter_tables_Vsa5.xlsx`** | **current** | replaces the cavern's flat specific cost with a size-dependent curve valid from 3.3 GWh |

The technology choice is not stable across these generations, so the workbook matters:
under Vsa2 the battery is always Li-ion NMC, while under Vsa4 and Vsa5 sodium-ion
displaces it from 2030 onwards (LFP wins in 2025, where sodium-ion still carries a
premium).

Fixed O&M is defined in the workbooks as a share of the **size-adjusted, per-MWh**
capital cost (2.5% NMC; 2.0% LFP, sodium-ion, cavern; 1.5% VRFB and Na-S; 2.35% tanks
as a 2%/4% blend over tank and compressor). It is therefore already per MWh and is
used unconverted.

---

## Configurations

`config.yaml` is the original single-case configuration used by the notebook. The
campaigns use the `config_Vsa5*` files, which add two keys:

```yaml
technology_capacity_bounds:      # absolute per-technology limits
  Hydrogen Storage:
    Salt cavern: {min: 3300, max: 150000}

kinetic_limited_h2_techs: ['Salt cavern', 'Compressed H2 tanks']
```

`technology_capacity_bounds` restricts a technology to the size range its cost data
is valid for; anything unlisted keeps the category-wide bound. Where a technology's
minimum exceeds the category maximum it becomes unavailable at that plant size — the
salt cavern at TenneT, for example.

`kinetic_limited_h2_techs` enforces a store-side rate limit `flow ≤ γ · capacity`,
the hydrogen analogue of a battery C-rate: γ = 1/23 h⁻¹ for tanks, 1/857 h⁻¹ for the
cavern. The compressor is inside the capex in both cases, so enforcing it keeps cost
and capability consistent. `config_Vsa5_nokin.yaml` and `config_Vsa5_bothkin.yaml`
exist for the sensitivity that established this.

---

## Results

![Example Pareto front](docs/img/pareto.png)

A front traces expected net profit against annualised CAPEX as the ε-constraint is
relaxed, with the technologies and sizes recorded at every point. The dotted line is the
matching PV-only baseline, so the vertical distance is what storage adds.

| Folder | Campaign | Runs |
| :--- | :--- | ---: |
| `pareto_runs_final_v2` | **reference**: Vsa5, v2, 4 sites × 2030/2040/2050 | 12 |
| `pareto_runs_final_v1` | same on the v1 dataset | 12 |
| `pareto_runs_2025_deterministic` | observed base year, single scenario | 4 |
| `pareto_runs_2025_stochastic` | observed base year, five scenarios | 4 |
| `pareto_runs_pvonly_v2` / `_v1` | no-storage baselines | 12 + 12 |
| `pareto_runs_pvonly_2025_det` / `_stoch` | no-storage baselines, 2025 | 4 + 4 |
| `pareto_runs_Vsa5_v2_CAISO_tank` / `_cavern` | tank-only vs cavern-only, gap 1e-4 | 3 + 3 |
| `pareto_runs`, `pareto_runs_v2`, `pareto_runs_Vsa4_v1_forced`, `pareto_runs_Vsa4_v2_forced`, `pareto_runs_Vsa5_v2_CAISO_forced` | earlier exploratory campaigns | 42 |

**The five exploratory campaigns predate the fixed-O&M correction and should not be
used for published numbers.** They understate storage fixed O&M by 1/γ and are kept
only for provenance.

`run_meta.json` beside every run records the scenario and mapping files, technology
database, `data_version`, `tech_data`, `dataset_tag`, `h2_case`, `selection`,
`mip_gap`, `time_limit`, ε bounds, the commit, and wall time.

---

## Reproducibility

* **`c62b6e8` is the campaign-exact commit.** Everything from `879abed` onwards
  changes no published number: the tightened hydrogen big-M, overridable paths and
  the single-point probe all post-date the runs.
* **Paths** default to the repository the script lives in; override with
  `ESC_MAIN_TREE`, and the solver with `GUROBI_ASL`.
* **The solver is not in the repository.** Gurobi 13.0.0 is used through the AMPL
  module under an academic licence. pip's `gurobipy` will not substitute — its
  size-limited licence rejects a model this size.
* **Results reproduce within the MIP gap, not bit-exactly.** Gurobi is deterministic
  for a given version and thread count, and thread count follows the CPU. Expect
  identical technology choices and capacities, with profits agreeing to ~0.1%.

Problem size, for reference: 13 selection binaries plus 2|T||W| = 2,880
mutual-exclusivity binaries; 209,643 rows, 45,344 columns, 584,425 non-zeros.
The deterministic base-year instance is 42,435 × 9,324 with 589 binaries.
Median solve time per ε point is 139 s stochastic, 2 s deterministic.

---

## Known issues

Open questions that would change results if resolved differently. None are fixed on
this branch.

**1. Is `capex_meur` per nameplate or per usable capacity?** The workbook says
"per kWh usable" for batteries but anchors on an all-in installed EPC figure
(200 EUR/kWh), which the literature quotes per nameplate. The model charges capex on
the full capacity variable while the state of charge is restricted to 10-90%, so only
80% is usable. If the basis is "usable", storage is over-costed by 25% — larger than
the fixed-O&M correction. The cavern is unambiguous: its cost is per tonne of *usable*
H₂ with cushion gas capitalised in, so the 10% floor double-counts the derating.

**2. Battery power conversion is free.** The workbook's Method sheet flags it:
PCS/DC-DC is excluded from capex as "a cost common to the DC bus", while `src/model.py`
enforces `charge_mw`/`discharge_mw` as a binding C-rate. The battery gets its power
rating for nothing, roughly 28% of system cost. The same sheet also calls those rates
"indicative only" — they are energy divided by an assumed duration, not sourced power
ratings.

**3. Converter floors dominate the hydrogen result.** `electrolyzer_capacity_min_ratio`
and `fuel_cell_capacity_min_ratio` of 0.1 force 58 MW of each at CAISO, ~91% of the
forced hydrogen cost, and more than the store's flow limit can use. Against the
PV-only baselines, three cases — CAISO 2030, NYISO 2030 and 2040 — are *worse* with
their best storage configuration than with none at all.

**4. "Build nothing" is inexpressible.** Selection is `== 1` per category, so every
solution contains all four component types. Relaxing to `<= 1` is a one-line change
and would settle whether hydrogen is ever built voluntarily.

**5. CAISO 2040 does not converge at `1e-3`.** 9 of 20 points hit the time limit in
both datasets. The cause is a weak root relaxation, not the data: with 13% of CAISO
hours priced below zero, the LP lets the exclusivity binaries sit fractional and
charge and discharge in the same hour, giving a root bound of 5.69 M€ against a true
optimum near 2.89 M€. Cuts close this to 1.19% at the root but only 0.83% after 8,000
nodes. Tightening the hydrogen big-M did not help. A valid inequality of the form
`z_charge/γ_ch + z_discharge/γ_dis ≤ z_cap` would cut the fractional loophole without
changing any integer solution; it has not been tested. At `1e-2` the same runs
complete in a quarter of the time with full fronts.

**6. The battery cap binds.** `battery_capacity_max_ratio = 10` is reached in several
runs, so the reported size is the bound rather than the optimum. The battery also
charges from the grid — at 50Hertz 2050 it discharges roughly 3.8× the plant's own
annual generation — so these are grid-connected merchant batteries co-located with a
solar farm, not self-charging solar-plus-storage plants.

# Techno-Economic Optimization Tool for Hybrid Energy Systems

This repository contains a Python-based optimization tool for conducting techno-economic analysis of hybrid energy storage systems. It uses Pyomo to model the system and a compatible solver (like Gurobi or CPLEX) to find the optimal combination of technologies and market bidding strategies. The primary goal is to generate a Pareto front that illustrates the trade-off between the total annualized cost of a system and the potential revenue it can generate by participating in electricity markets.

![Case-study photovoltaic plants](docs/img/sites.png)

The case study follows four operating or permitted utility-scale PV plants, two in
Germany and two in the United States, each pair split across two system-operator areas
so the same technology meets two market environments.

> **Studying the four case-study plants?** [RUNS.md](RUNS.md) documents the campaigns
> on this branch: how to run one, the scenario and technology data pipelines, where the
> results live, and how to reproduce them.

## Table of Contents
1.  [Features](#features)
2.  [Project Structure](#project-structure)
3.  [Installation](#installation)
4.  [Quick Start Guide](#quick-start-guide)
5.  [Configuration (`config.yaml`)](#configuration)
6.  [Database Management](#database-management)
7.  [Scenario generation process](#scenario-generation-process)
8.  [Raw data sources](#raw-data-sources)
9.  [Figures and tables of the revised paper](#figures-and-tables-of-the-revised-paper)
10. [License](#license)
 

## Features
* **Dynamic Technology Selection**: Optimizes over a user-defined set of battery, hydrogen storage, electrolyzer, and fuel cell technologies.
* **Database Driven**: All technology parameters are loaded from an external Excel database, making it easy to add or modify technologies.
* **Stochastic Market Participation**: Models bidding in day-ahead and balancing markets under uncertainty using scenario data.
* **Pareto Front Generation**: Uses the epsilon-constraint method to automatically generate a Pareto front of optimal solutions, trading off cost vs. profit.
* **Modular Codebase**: Separates data loading, model building, and experimental execution for clarity and maintainability.
* **Centralized Configuration**: All experimental parameters are controlled from a single `config.yaml` file.

## Project Structure
The project is organized to separate logic, data, and experiments, with key files involving:

```text
/
|-- /data/
|   |-- dataset_v1/, dataset_v2/        # scenario generator output (v2 adds price scenarios)
|   |-- results_de/, results_de_v2/     # run-ready combined files + day-to-cluster mappings
|   |-- results_usa/, results_usa_v2/   #   named <stem>_<tag>.csv, selected with --dataset-tag
|   |-- surface_parameter_tables_Vsa*.xlsx  # technology cost surfaces (Vsa5 is current)
|   |-- tech_db/                        # per-plant technology databases built from those
|   |-- pareto_runs_*/                  # campaign results, one folder per campaign
|
|-- /src/
|   |-- loader.py             # loads scenario, mapping and technology data
|   |-- model.py              # the Pyomo model (build_model)
|
|-- /dataset_builder/         # scenario generation: weather, generation, prices, scenarios
|
|-- run_pareto.py             # campaign driver: sweeps the Pareto front for any case
|-- build_tech_db_vsa2.py     # builds a per-plant technology database from a workbook
|-- make_deterministic_2025.py# collapses the 2025 base year to a single scenario
|-- diag_h2.py, probe_point.py# diagnostics: hydrogen dispatch, single-point solves
|-- plot_*.py, make_nature_*.py, ne_style.py   # figures and tables of the first submission
|-- /paper_scripts/           # figures and tables of the revised paper (curtailment base case)
|
|-- config.yaml               # single-case configuration (used by the notebook)
|-- config_Vsa5*.yaml         # campaign configurations
|-- experiment_runner.ipynb   # interactive single-case runner
|-- database_management.ipynb # wide -> long technology database conversion
|-- RUNS.md                   # campaign guide: data, results, reproducibility, known issues
|
|-- /scenario_generation2/    # earlier scenario work, superseded by dataset_builder/
|-- /archive/                 # old notebooks and early exploration
```


## Installation
Follow these steps to set up your environment.

### Prerequisites
* Python 3.8+
* A powerful MILP (Mixed-Integer Linear Programming) solver. This guide uses **Gurobi** using AMPL, for which free academic licenses are available.


### Step 1: Clone the Repository
Open your terminal, navigate to your desired directory, and clone this repository:
```bash
git clone https://github.com/ducanhnguyen99/energy-storage-cost-calculator.git
cd energy-storage-cost-calculator
```

### Step 2: Create Environment and Install Python Dependencies
First, create and activate a virtual environment named `.venv` to keep your project dependencies isolated:
```bash
# Create the virtual environment
python -m venv .venv

# Activate it (Windows)
./.venv/Scripts/activate

# Activate it (macOS/Linux)
source .venv/bin/activate
```

With the virtual environment active, install the required Python packages:


```bash
pip install pyomo amplpy pandas numpy matplotlib pyyaml openpyxl jupyter ipykernel
```

#### For VS Code Users
If you are using a virtual environment in Visual Studio Code, you need to register it as a Jupyter kernel so you can select it in your notebook:

```bash
python -m ipykernel install --user --name=.venv --display-name "Python (.venv)"
```

### Step 3: Install a Solver via AMPL
This model is complex and requires a high-performance solver, installed through the
`amplpy` module so that licensing and paths are handled for you.

> **pip's `gurobipy` is not sufficient.** It ships a size-limited licence that rejects
> this model outright (`Model too large for size-limited license`), so Pyomo's
> `gurobi_direct` interface cannot be used. The campaigns call the AMPL driver
> (`gurobi_ampl` → `ampl_module_gurobi/bin/gurobiasl`) under an academic licence
> instead. `run_pareto.py` finds it automatically; override with the `GUROBI_ASL`
> environment variable if your AMPL module lives elsewhere.
```bash
# Install solver modules (e.g., Gurobi and CPLEX)
python -m amplpy.modules install cplex gurobi

# Activate your license (e.g., free community or academic license)
python -m amplpy.modules activate <your-license-uuid>
```

## Quick Start Guide

Running an experiment involves three simple steps:

1.  **Configure Your Experiment in `config.yaml`**: This file is the **single source of truth** for the main `experiment_runner.ipynb`.
    * Under the `experiment` section, define the list of technologies you want the model to choose from.
    * Adjust market prices, the discount rate, or other parameters under `model_params` as needed.
    * **Note**: File paths in the `config.yaml` are relative, so they shouldn't need changing if you maintain the project structure.

2.  **Run the Main Notebook**: Open and run the cells in the `experiment_runner.ipynb` Jupyter Notebook and **select the correct kernel from your newly created virtual environment**.
    * **Solver Path Note**: The tool should automatically find your installed solver. If you encounter a "solver not found" error, you may need to specify the executable path manually within the `config.yaml`. You can find the path by running this command in your terminal:
    ```bash
    python -m amplpy.modules find gurobi
    ```
   You would then update the solver path variable in the `config.yaml` accordingly and restart the notebook kernel to update the setting.

3. **Analyze the Results**: The notebook will automatically execute the entire workflow:

   * Load all data based on your configuration.

   * Build the Pyomo optimization model.

   * Determine the optimal range for the cost vs. revenue trade-off.

   * Run the optimization loop to generate the Pareto front.

   * Display a table of results and generate a plot visualizing the Pareto front, with points colored by the chosen technology combination.

## Configuration (`config.yaml`)

This is the central control panel for the tool. It is divided into several sections:

* **`paths`**: Specify the file locations and executable paths for your input data and solver.

* **`model_params`**: Define core economic and physical parameters of the model.
    * `market_prices`, the grid capacity limit (`Emax`), and the `discount_rate`.
    * `epsilon_steps`: **Set the number of points** to compute for the Pareto front. A higher number gives a more detailed curve but takes longer to run.

* **`experiment`**: The most important section. Here you define the `technologies_to_optimize` by providing a list of tuples `['tech_name', year, 'scenario']` for each component type (Battery, Fuel Cell, etc.). The model will only consider these technologies in its optimization.


## Database Management

This section details the structure and management of the input data files. The model's flexibility is entirely dependent on the correct formatting of these files.

### Technology Database (`energy_storage_components_data_melted_long.csv`)

This file is the core of the model's techno-economic data. It uses a "long" or "melted" data format, which is essential for allowing the `src/loader.py` module to flexibly filter and select any combination of technologies, years, and scenarios. A utility notebook, `database_management.ipynb`, is provided to help convert a more human-readable wide-format Excel sheet into this required long format. One can very easily add additional technology scenarios or experiments, e.g. adjusting for different scenarios where a technology might become more feasible due to better capacity and lower price. To do this, simply add another row in the easily readable Excel file `energy_storage_components_data.xlsx`, specifying all values in their respective units, as they are all required for calculation. Afterwards run the second section of `database_management.ipynb` "Pivot Manually Updated Wide Format to Long Format" to obtain the long format data which will be saved in the proper location for further use. The main notebook will automatically use this updated data.

For the case-study campaigns this database is not edited by hand: `build_tech_db_vsa2.py`
generates it from a `surface_parameter_tables_Vsa*.xlsx` cost surface, averaged over the
capacity range the model can actually choose from, so it is rebuilt per plant size.
**`surface_parameter_tables_Vsa5.xlsx` is the current workbook**, used for every result
that should be quoted; Vsa2 and Vsa4 remain only so earlier campaigns can be traced. See
[RUNS.md](RUNS.md#technology-data).

The required columns are:

| Column      | Data Type | Description                                                                                             | Example                    |
| :---------- | :-------- | :------------------------------------------------------------------------------------------------------ | :------------------------- |
| `component` | string    | The high-level category of the technology. Must match the keys in the `config.yaml` experiment section. | `Battery`                  |
| `tech_name` | string    | The specific name of the technology.                                                                    | `Lithium-ion`              |
| `year`      | integer   | The year for which the data is valid (e.g., for cost projections).                                      | `2015`                     |
| `est`       | string    | The estimation scenario for the data (e.g., 'ctrl' for central, 'high' for high cost).                  | `ctrl`                     |
| `variable`  | string    | The name of the parameter. **Must exactly match** the names used in `src/loader.py`.                   | `capex_meur`               |
| `value`     | float     | The numerical value of the parameter.                                                                   | `0.35`                     |

### Scenario Data

The model reads one combined file per site, holding generation **and** prices for every
representative day and scenario — for example
`data/results_de_v2/dataset_DE_50HZ_weesow_2025-2050_actual.csv`. Older single-year files
such as `50Hertz_2050 (1).csv` follow the reduced format below and are kept for reference.

The required columns are:

| Column         | Data Type | Description                                                                                               | Example       |
| :------------- | :-------- | :-------------------------------------------------------------------------------------------------------- | :------------ |
| `Season`       | string    | The season for the representative day.                                                                    | `Spring`      |
| `Cluster`      | integer   | An identifier for the representative day (cluster) within that season.                                    | `1`           |
| `Cluster_Prob` | float     | The probability of occurrence for this specific representative day (cluster) within its season.             | `0.38`        |
| `Scenario_ID`  | integer   | An identifier for a specific scenario (e.g., a specific wind/solar pattern) within that cluster.          | `1`           |
| `Hour_0`...`Hour_23` | float     | The energy value (e.g., in MW) for each hour of the day for that specific scenario.                       | `15.7`        |

The combined files used by the campaigns carry, in addition: `Area`, `Farm`, `Farm_MW`,
`Year` and `Season_Prob` as identifiers, and four hourly blocks —
`PV_Hour_0..23`, `Price_Hour_0..23`, `Price_Up_Hour_0..23` and `Price_Down_Hour_0..23`.
Each is paired with a `day_to_cluster_mapping_*.csv` giving, for every real calendar day
of the vintage, the season and cluster whose representative profile applies. That mapping
is what allows hydrogen storage to carry energy between days and seasons.

### Scenario generation process

![Scenario inputs](docs/img/scenarios.png)

Scenarios are built by `dataset_builder/`, from reanalysis weather through an explicit
physical chain — not by fitting a learner to calendar time. The full method, including
sources and coefficients, is in `dataset_builder/METHODS.md`.

1. **Weather** (`weather.py`) — hourly irradiance, temperature and wind for each site's
   coordinates from the ERA5 reanalysis, 2015-2025, in local standard time (no daylight
   saving, so every day has exactly 24 hours).
2. **Generation** (`generation.py`) — solar position (Reda & Andreas), transposition to
   the plane of array (Hay & Davies), single-axis tracking with backtracking for the US
   plants, Sandia cell temperature, PVWatts DC power, a 14% system loss and an inverter
   clipped at the AC nameplate.
3. **Projection** — three deterministic factors applied to each of the eleven weather
   years: module degradation, a CMIP6 surface-radiation trend and an optional repowering
   term. Making the projection explicit is deliberate: a tree-based regressor with the
   calendar year as a feature cannot extrapolate past its training data, so every split
   saturates at the last observed year and the trend vanishes from the output.
4. **Prices** (`prices.py`, `price_scenarios.py`) — observed day-ahead prices for the
   base year, rescaled by a market-specific level factor and a merit-order term that
   depresses hours of high solar output. Balancing legs come from observed regulation
   prices where the market publishes them, and from a spread around the day-ahead price
   where it does not. US prices are converted to EUR at the 2025 ECB mean rate.
5. **Representative days** (`scenarios.py`) — four astronomical seasons, each partitioned
   by k-means into three clusters of *shape-normalised* daily profiles, so clusters
   separate operating regimes rather than sunny from dull days. Probabilities come from
   actual day counts.
6. **Scenario draws** — a PCA with at most five components per (season, cluster), from
   which five profiles are drawn and clipped to the AC nameplate, giving 4 × 3 × 5 = 60
   generation scenarios per site and vintage. In the v2 datasets each draw additionally
   carries its own price vector, conditioned on that draw's own generation.
7. **Assembly** (`combine_stochastic.py`) — stacks the vintages into the run-ready files
   in `data/results_de(_v2)` and `data/results_usa(_v2)`, and emits the chronological
   day-to-cluster mapping that lets hydrogen storage carry energy across the year.

## Raw data sources

All raw inputs are public. The downloads used for the paper are stored in
`dataset_builder/.cache/` (gzipped CSVs), so the datasets rebuild without downloading
anything:

```bash
python -m dataset_builder.run_all              # uses the stored downloads
python -m dataset_builder.run_all --no-cache   # downloads everything again
```

| Data | Used for | Source | Access |
|---|---|---|---|
| Hourly irradiance, temperature and wind, 2015–2025 (ERA5 reanalysis) | PV generation of the four plants | Open-Meteo historical weather API, <https://archive-api.open-meteo.com/v1/archive> | No key; CC BY 4.0 |
| German day-ahead prices (DE-LU), 2025 | German price scenarios | Fraunhofer ISE Energy-Charts API, <https://api.energy-charts.info/price?bzn=DE-LU> (republishes Bundesnetzagentur SMARD / EPEX SPOT results) | No key; CC BY 4.0 |
| CAISO day-ahead prices (node `TH_SP15_GEN-APND`) and regulation up/down prices (`AS_SP26`), 2025 | Solar Star price scenarios | CAISO OASIS, <http://oasis.caiso.com/oasisapi/SingleZip> (`PRC_LMP` and `PRC_AS`, day-ahead market) | No key; at most 31 days per request |
| NYISO zonal day-ahead prices and regulation capacity prices, 2025 | Cider price scenarios | NYISO public data archive, <http://mis.nyiso.com/public/csv/damlbmp/> and <http://mis.nyiso.com/public/csv/damasp/> (monthly zip files) | No key |
| USD→EUR exchange rate, 2025 mean | Converting US prices to EUR | European Central Bank reference rates, via <https://api.frankfurter.dev> | No key |
| Hourly grid CO2 intensity, Germany, 2025 | CO2 accounting of grid power | CO2Map.de (University of Freiburg, INATECH), <https://www.co2map.de> | CC BY 4.0 |
| Hourly grid CO2 emissions, CAISO and NYISO, 2025 | CO2 accounting of grid power | U.S. EIA Hourly Electric Grid Monitor (EIA-930), <https://www.eia.gov/electricity/gridmonitor/> (`CISO.xlsx`, `NYIS.xlsx`) | Public domain |
| Projected annual grid CO2 intensity, 2030–2050 | CO2 accounting of grid power | Germany: UBA *Treibhausgas-Projektionen 2026* (with-measures scenario); United States: EIA *Annual Energy Outlook 2026* (reference case) | Public reports |

The details of each source (variables, time zones, conversions, known issues) are in
`dataset_builder/METHODS.md`. The grid CO2 files are in `data/emissions/`, described in
`data/emissions/README.md`. The gas, carbon and hydrogen price assumptions are listed
with their sources in `reports/Hydrogen economics parameter sources.md`.

The folders `data/raw_data/`, `data/raw_usa/`, `data/da_germany/` and
`data/tso_data_germany/` are listed in `.gitignore`. They belong to an earlier data
pipeline and are not needed for the paper.

## Figures and tables of the revised paper

The folder `paper_scripts/` draws the figures and tables of the revised paper from the
results stored in `data/`. Nothing has to be solved again:

```bash
python paper_scripts/make_tables.py                # Tables 1-2 and the Extended Data tables
python paper_scripts/make_figures.py               # all figures
python paper_scripts/make_figures.py fig2 fig6     # selected figures
```

The outputs go to `paper_scripts/figures/` and `paper_scripts/tables/`, which are not
tracked. All of them use the base case, in which the plant may curtail PV. The older
scripts in the top folder (`make_nature_*.py`, `plot_*.py`) make the figures of the
first submission and are kept unchanged.

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

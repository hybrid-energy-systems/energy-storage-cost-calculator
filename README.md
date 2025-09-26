# Techno-Economic Optimization Tool for Hybrid Energy Systems

This repository contains a Python-based optimization tool for conducting techno-economic analysis of hybrid energy storage systems. It uses Pyomo to model the system and a compatible solver (like Gurobi or CPLEX) to find the optimal combination of technologies and market bidding strategies. The primary goal is to generate a Pareto front that illustrates the trade-off between the total annualized cost of a system and the potential revenue it can generate by participating in electricity markets.

## Table of Contents
1.  [Features](#features)
2.  [Project Structure](#project-structure)
3.  [Installation](#installation)
4.  [Quick Start Guide](#quick-start-guide)
5.  [Configuration (`config.yaml`)](#configuration)
6.  [Database Management](#database-management)
7.  [Scenario generation process](#scenario-generation-process)
8.  [License](#license)
 

## Features
* **Dynamic Technology Selection**: Optimizes over a user-defined set of battery, hydrogen storage, electrolyzer, and fuel cell technologies.
* **Database Driven**: All technology parameters are loaded from an external Excel database, making it easy to add or modify technologies.
* **Stochastic Market Participation**: Models bidding in day-ahead and balancing markets under uncertainty using scenario data.
* **Pareto Front Generation**: Uses the epsilon-constraint method to automatically generate a Pareto front of optimal solutions, trading off cost vs. revenue.
* **Modular Codebase**: Separates data loading, model building, and experimental execution for clarity and maintainability.
* **Centralized Configuration**: All experimental parameters are controlled from a single `config.yaml` file.

## Project Structure
The project is organized to separate logic, data, and experiments, with key files involving:

```text
/
|-- /data/
|   |-- 50Hertz_2050 (1).csv  # Example scenario data for renewable energy production
|   |-- energy_storage_components_data_melted_long.csv # Long Database of all technology parameters for the Model
|   |-- energy_storage_components_data.xlsx # Wide Readable Database of all technology parameters
|
|-- /src/
|   |-- data_loader.py        # Functions to load and process data from the /data folder.
|   |-- data_cleaner.py       # Functions to clean data from the /data folder.
|   |-- model.py              # Contains the core build_model function that defines the Pyomo model.
|
|-- config.yaml               # The main configuration file. EDIT THIS to set up your experiment.
|-- experiment_runner.ipynb   # The main Jupyter Notebook to run experiments and visualize results.
|-- README.md                 # This documentation file.
|-- database_management.ipynb # The Jupyter Notebook to convert manually edited database into long format for automatic processing.

|-- /scenario_generation2/    # The forecasting approach to generate the scenario data.
|-- /archive/                 # Archive of the project including old notebooks and beginning exploration.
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
This model is complex and requires a high-performance solver. The recommended method is to install it using the `amplpy` Python module, which simplifies licensing and path management.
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

This file is the core of the model's techno-economic data. It uses a "long" or "melted" data format, which is essential for allowing the `data_loader.py` script to flexibly filter and select any combination of technologies, years, and scenarios. A utility notebook, `database_management.ipynb`, is provided to help convert a more human-readable wide-format Excel sheet into this required long format. One can very easily add additional technology scenarios or experiments, e.g. adjusting for different scenarios where a technology might become more feasible due to better capacity and lower price. To do this, simply add another row in the easily readable Excel file `energy_storage_components_data.xlsx`, specifying all values in their respective units, as they are all required for calculation. Afterwards run the second section of `database_management.ipynb` "Pivot Manually Updated Wide Format to Long Format" to obtain the long format data which will be saved in the proper location for further use. The main notebook will automatically use this updated data.

The required columns are:

| Column      | Data Type | Description                                                                                             | Example                    |
| :---------- | :-------- | :------------------------------------------------------------------------------------------------------ | :------------------------- |
| `component` | string    | The high-level category of the technology. Must match the keys in the `config.yaml` experiment section. | `Battery`                  |
| `tech_name` | string    | The specific name of the technology.                                                                    | `Lithium-ion`              |
| `year`      | integer   | The year for which the data is valid (e.g., for cost projections).                                      | `2015`                     |
| `est`       | string    | The estimation scenario for the data (e.g., 'ctrl' for central, 'high' for high cost).                  | `ctrl`                     |
| `variable`  | string    | The name of the parameter. **Must exactly match** the names used in `data_loader.py`.                   | `capex_meur`               |
| `value`     | float     | The numerical value of the parameter.                                                                   | `0.35`                     |

### Scenario Data (`50Hertz_2050 (1).csv`)

This file provides the stochastic input for the model, representing uncertain renewable energy generation across different representative days and scenarios.

The required columns are:

| Column         | Data Type | Description                                                                                               | Example       |
| :------------- | :-------- | :-------------------------------------------------------------------------------------------------------- | :------------ |
| `Season`       | string    | The season for the representative day.                                                                    | `Spring`      |
| `Cluster`      | integer   | An identifier for the representative day (cluster) within that season.                                    | `1`           |
| `Cluster_Prob` | float     | The probability of occurrence for this specific representative day (cluster) within its season.             | `0.38`        |
| `Scenario_ID`  | integer   | An identifier for a specific scenario (e.g., a specific wind/solar pattern) within that cluster.          | `1`           |
| `Hour_0`...`Hour_23` | float     | The energy value (e.g., in MW) for each hour of the day for that specific scenario.                       | `15.7`        |

### Scenario generation process
1. Data Preparation
    1. Import PV time series (e.g. TenneT.csv).
    2. Select the PV generation column.
    3. Remove nighttime values (set PV=0 for 22:00–04:00).
    4. Optionally, rescale PV production to represent a single plant using capacity factors.

2. Feature Engineering
    1. Extract time features: year, hour, month, day of year.
    2. Add cyclical encodings (sin/cos of hour).
    3. Interaction feature (Hour × Month).

3. Model Training
    1. Use LightGBM regression to model PV output as a function of time features.
    2. Chronological 80/20 split for train/test.
    3. Evaluate model accuracy with 𝑅^2

4. Future Forecast
    1. Generate an hourly time index for the year 2040.
   2.  Apply same features as above.
    3. Predict PV output with trained LightGBM.
    4. Clip negative predictions to zero.

5. Season Assignment
    1. Assign each day in 2040 to a season (Winter, Spring, Summer, Fall).
    2. Create daily profiles (rows = days, columns = 24 hours).
    3. Clustering Daily Profiles
    4. Normalize daily profiles (each divided by its daily max).
    5. Standardize and apply KMeans clustering (3 clusters per season).
    6. Estimate probabilities of each cluster (relative frequency).
    7. For each cluster, build PCA models to capture main variability.

6. Scenario Generation
    1. From each cluster’s PCA distribution:
    2. Sample random realizations using multivariate normal.
    3. Reconstruct daily PV profiles.
    4. Force physically realistic corrections (negative → 0, night hours → 0).

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

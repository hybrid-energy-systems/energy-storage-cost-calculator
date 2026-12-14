# Grid CO2 emission factors

Inputs for the CO2 accounting of hydrogen made with grid electricity (case C). Retrieved on 2 December 2026. Source notes are in `research_notes/Phase0 sources Dec 2026/`.

## Hourly series, calendar year 2025

| File | Area | Content | Source and licence |
|---|---|---|---|
| `DE_co2map_hourly_2025.csv` | Germany (proxy for DE-LU) | Hourly CO2 intensity in g/kWh, consumption-based and production-based, direct CO2. UTC. Time averages 287.6 and 338.4 g/kWh | CO2Map.de (University of Freiburg, INATECH) API, `ConsumptionIntensityHistorical` and `ProductionIntensityHistorical`, state=DE. CC BY 4.0, attribute to "CO2Map.de" |
| `CISO_eia930_hourly_co2_2025.csv` | CAISO balancing authority | Hourly CO2 emissions (t) generated, imported, exported and consumed, and intensities (lbs/kWh) for generated and consumed electricity. UTC and local time | U.S. EIA Hourly Electric Grid Monitor (EIA-930), `CISO.xlsx` (file updated 1 Dec 2026). Public domain |
| `NYIS_eia930_hourly_co2_2025.csv` | NYISO balancing authority | As above | EIA-930, `NYIS.xlsx`. Public domain |

EIA-930 values imports from Canada and Mexico at the US average rate, which biases NYISO's consumption-based intensity upward by about 15 g/kWh. Production-based 2025 means are 164 (CISO) and 246 (NYIS) g/kWh; consumption-based means are 181 and 263.

CAISO's own 5-minute series (`caiso.com/outlook/history/YYYYMMDD/co2.csv`) was not copied, because CAISO's terms of use restrict redistribution.

## Annual averages and projections (g CO2/kWh)

| Area | 2025 | 2030 | 2040 | 2050 | Source |
|---|---|---|---|---|---|
| Germany | 344 (UBA electricity mix; 330 consumption basis) | 121.1 | 47.6 | 43.3 | UBA, *Treibhausgas-Projektionen 2026*, with-measures scenario, emission factor of electricity generation (Data Cube, DL-DE-BY-2.0) |
| California | 164 (EIA-930 CISO production basis; 181 consumption) | 137 | 63 | 73 | EIA AEO2026 reference case (current law). SB 100 targets 90/95/100 % clean in 2035/2040/2045 |
| New York | 246 (EIA-930 NYIS production basis; 263 consumption) | 159 | 92 | 112 | EIA AEO2026 reference case. AEO does not enforce New York's 2040 zero-emission target (PSL §66-p) |

For 2030–2050 the 2025 hourly shape can be rescaled to the projected annual mean. That is a modelling choice: future hourly shapes will have more zero-carbon midday hours.

## Legal accounting values

- **EU, RFNBO (Delegated Regulation 2023/1185):**
  - Threshold: 70 % savings against 94 g CO2e/MJ, i.e. at most 3.384 kg CO2e/kg H2.
  - Non-renewable grid electricity counts at the country value from Part C, Table A: Germany 99.3 g CO2e/MJ = 357.5 g/kWh (2020 data), "until more recent data becomes available".
  - Electricity meeting the additionality and correlation rules of 2023/1184 counts as fully renewable (zero).
- **US, 45V (26 CFR §1.45V-4):** grid electricity without qualifying certificates counts at the 45VH2-GREET regional annual average, California 0.23 and New York 0.28 kg CO2e/kWh (life-cycle). Hourly matching applies from 2030. The credit is only for facilities that begin construction before 1 January 2028.

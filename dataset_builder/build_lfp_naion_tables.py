"""
Build comparable Li-ion LFP and Sodium-ion surface parameter tables for Vsa2.

Both chemistries are put on ONE consistent basis so that a head-to-head
technology choice in the MILP reflects the chemistries, not two institutions'
costing conventions (the flaw in the existing NMC-vs-LFP pair, where NMC comes
from DEA and LFP from NREL Mid).

Basis
-----
* Cost level   : European front-of-meter EPC, 4 h LFP, all-in installed.
                 $180-260/kWh (BNEF / market surveys 2025-26) -> EUR 200/kWh mid.
* Cost shape   : NREL 2025 Mid trajectory (2025/30/40/50 = 1.000/0.859/0.680/0.548).
                 Level is re-anchored to Europe; the learning shape is kept.
* Scope        : EUR2025, energy-side installed, PCS / DC-DC excluded --
                 IDENTICAL to the existing Vsa2 battery sheets, so the new
                 sheets drop in without touching the model's cost convention.
* Na-ion       : priced as a ratio to LFP (see NAION_RATIO). Cells are at rough
                 parity with LFP today at low volume; BNEF expects sodium to
                 undercut LFP on $/kWh by 2027-28. The structurally lower raw
                 material bill is partly given back at system level by lower
                 energy density (95-160 Wh/kg vs 160-200), which raises
                 container / land / BoP cost per kWh -- hence a long-run
                 discount of ~10%, not ~50%.
* Scaling      : c(E) = c_ref * (E / E_ref)^(alpha - 1), alpha = 0.95, the same
                 modular exponent Vsa2 uses for Li-ion. Valid 1-300 MWh.

Every assumption below is a named constant -- change it in one place.
"""

import numpy as np
import pandas as pd

OUT = 'data/surface_parameter_tables_Vsa2_LFP_NaIon.xlsx'
YEARS = [2025, 2030, 2040, 2050]
SIZES = np.arange(1, 301)          # MWh, matches the Vsa2 battery sheets
E_REF = 100.0                      # MWh, typical European FTM project
ALPHA = 0.95
DURATION_H = 4.0

# --- cost anchor -------------------------------------------------------------
LFP_TOTAL_2025 = 200_000.0         # EUR/MWh, all-in installed, EU FTM 4 h
ENERGY_SHARE = 0.7216              # energy-side share (same split Vsa2 uses)
LFP_SHAPE = {2025: 1.000, 2030: 0.859, 2040: 0.680, 2050: 0.548}   # NREL Mid
NAION_RATIO = {2025: 1.15, 2030: 0.97, 2040: 0.92, 2050: 0.90}     # vs LFP

FOM_SHARE = 0.020                  # fixed O&M as a share of capex per year.
                                   # NREL ATB uses 0.025 (incl. augmentation);
                                   # European O&M contracts imply ~0.015.
VAR_OM = 0.5                       # EUR/MWh throughput, same for both (real
                                   # BESS var O&M is ~0-1; giving one chemistry
                                   # 0 and the other 2.5 is what distorted the
                                   # existing NMC/LFP pair).

# --- performance -------------------------------------------------------------
# roundtrip is AC, system level. lifetime is calendar years. cycle_life is
# equivalent full cycles to 80% retention, de-rated from manufacturer claims.
SPEC = {
    'Li-ion LFP': {
        'roundtrip':  {2025: 0.880, 2030: 0.900, 2040: 0.910, 2050: 0.910},
        'lifetime':   {2025: 20,    2030: 20,    2040: 22,    2050: 25},
        'cycle_life': {2025: 6000,  2030: 8000,  2040: 10000, 2050: 12000},
        'standing_loss': 0.1,       # % of SOC per day
    },
    'Sodium-ion': {
        'roundtrip':  {2025: 0.870, 2030: 0.890, 2040: 0.900, 2050: 0.900},
        'lifetime':   {2025: 20,    2030: 22,    2040: 25,    2050: 25},
        'cycle_life': {2025: 8000,  2030: 12000, 2040: 15000, 2050: 15000},
        'standing_loss': 0.1,
    },
}

COLUMNS = ['storage_capacity_mwh', 'duration_hr', 'charge_mw', 'discharge_mw',
           'capex_meur', 'capex_per_mwh', 'fixed_om_per_mwh_annual',
           'var_om_per_mwh', 'charge_efficiency', 'discharge_efficiency',
           'roundtrip_efficiency', 'lifetime_years', 'cycle_life',
           'standing_loss_pct_per_day', 'regime']


def c_ref(tech, year):
    """Energy-side specific capex at E_REF, EUR/MWh."""
    lfp = LFP_TOTAL_2025 * ENERGY_SHARE * LFP_SHAPE[year]
    return lfp if tech == 'Li-ion LFP' else lfp * NAION_RATIO[year]


def build_sheet(tech, year):
    spec = SPEC[tech]
    rte = spec['roundtrip'][year]
    cap = c_ref(tech, year) * (SIZES / E_REF) ** (ALPHA - 1.0)
    return pd.DataFrame({
        'storage_capacity_mwh': SIZES,
        'duration_hr': DURATION_H,
        'charge_mw': SIZES / DURATION_H,
        'discharge_mw': SIZES / DURATION_H,
        'capex_meur': SIZES * cap / 1e6,
        'capex_per_mwh': cap,
        'fixed_om_per_mwh_annual': cap * FOM_SHARE,
        'var_om_per_mwh': VAR_OM,
        'charge_efficiency': np.sqrt(rte),
        'discharge_efficiency': np.sqrt(rte),
        'roundtrip_efficiency': rte,
        'lifetime_years': spec['lifetime'][year],
        'cycle_life': spec['cycle_life'][year],
        'standing_loss_pct_per_day': spec['standing_loss'],
        'regime': 'power law',
    })[COLUMNS]


SOURCE = {
    'Li-ion LFP': ('European FTM EPC 4 h all-in EUR 200/kWh (BNEF ESS cost survey / '
                   'EU EPC range $180-260/kWh); energy share 0.7216; NREL 2025 Mid '
                   'decline shape; exponent 0.95'),
    'Sodium-ion': ('Priced off the same LFP anchor via a cost ratio (1.15/0.97/0.92/0.90); '
                   'CATL parity-by-end-2026 guidance, BNEF sodium-undercuts-LFP 2027-28; '
                   'cycle life de-rated from CATL/Hithium/HiNa claims; exponent 0.95'),
}

index_rows, sheets = [], {}
for tech in ['Li-ion LFP', 'Sodium-ion']:
    for year in YEARS:
        name = f'{tech}_{year}'
        sheets[name] = build_sheet(tech, year)
        index_rows.append({
            'Sheet': name, 'Component': 'Battery', 'Technology': tech, 'Year': year,
            'Size column': 'storage_capacity_mwh', 'From': 1, 'To': 300, 'Step': 1,
            'Rows': 300,
            'Capex basis': 'EUR per kWh, energy-side installed (PCS / DC-DC excluded as common cost)',
            'Source': SOURCE[tech],
        })

method = [
    'Comparable LFP / sodium-ion tables for Vsa2 - method and inputs',
    ('All monetary values EUR2025, energy-side installed, PCS / DC-DC excluded as a cost common '
     'to the DC bus. Identical scope to the existing Vsa2 battery sheets, so these drop in '
     'without changing the model cost convention.'),
    ('Purpose: put two candidate chemistries on ONE source basis. The existing NMC (DEA) vs LFP '
     '(NREL Mid) pair compares two costing conventions, not two chemistries, and makes NMC '
     'dominate on capex, lifetime and efficiency simultaneously - which is the reverse of the '
     'real market, where LFP is 10-20% cheaper and holds essentially the whole stationary market.'),
    (f'Cost anchor: European front-of-meter EPC, 4 h LFP, all-in installed = '
     f'{LFP_TOTAL_2025/1000:.0f} EUR/kWh in 2025 (mid of the $180-260/kWh EU EPC range; BNEF '
     f'global turnkey 4 h was $110/kWh, Europe carries EPC and grid-connection premium). '
     f'Energy-side = total x {ENERGY_SHARE}.'),
    ('Cost trajectory: the NREL 2025 Mid decline shape '
     f'({"/".join(f"{v:.3f}" for v in LFP_SHAPE.values())} for 2025/2030/2040/2050) applied to the '
     'European level. The NREL shape is a credible learning curve; only its US fully-loaded '
     'level was the problem.'),
    ('Sodium-ion: priced as a ratio to LFP '
     f'({"/".join(f"{v:.2f}" for v in NAION_RATIO.values())}). First-generation HiNa/CATL cells sit '
     'at rough parity with LFP today at low volume, hence the 2025 premium; BNEF expects sodium to '
     'undercut LFP on $/kWh by 2027-28 on a structurally lower raw-material bill (no lithium, no '
     'copper foil). The long-run discount is held to ~10% because lower energy density '
     '(95-160 Wh/kg vs 160-200) gives part of the cell saving back as container, land and BoP '
     'cost per kWh at system level.'),
    (f'Scaling: c(E) = c_ref x (E/E_ref)^(alpha-1), E_ref = {E_REF:.0f} MWh, alpha = {ALPHA}, '
     'valid 1-300 MWh; above 300 MWh hold the specific cost constant. Note alpha = 0.95 is flat at '
     'the small end (a 1 MWh C&I system is really 2-3x the EUR/kWh of a utility system), but '
     'config.yaml sets battery_capacity_min = 32 MWh so rows 1-31 are never reachable.'),
    (f'Fixed O&M = {FOM_SHARE:.1%} of size-adjusted capex per year (NREL ATB uses 2.5% incl. '
     f'augmentation; European O&M contracts imply ~1.5%). Variable O&M = {VAR_OM} EUR/MWh '
     'throughput for BOTH chemistries - real BESS variable O&M is ~0-1 EUR/MWh, and giving one '
     'chemistry 0 and the other 2.5 was an artefact of the old source mixing.'),
    ('Charge and discharge efficiency = sqrt(round-trip). Round-trip is AC at system level: LFP '
     '0.88 -> 0.91, sodium-ion 0.87 -> 0.90 (sodium cells report 94-97% DC but run at lower '
     'voltage / higher current, costing roughly 1 pp at AC system level).'),
    ('Lifetime is calendar years; cycle_life is equivalent full cycles to 80% retention, de-rated '
     'from manufacturer claims (CATL 15,000+, Hithium/Envision 20,000+, HiNa 8,000-10,000 for '
     'sodium; 6,000-10,000 warranty cycles for grid LFP). NOTE: the MILP does not currently read '
     'cycle_life - it sizes on calendar lifetime only - so a cycle-limited degradation constraint '
     'would be needed for these to bite.'),
    ('KNOWN GAP inherited from Vsa2: power conversion is excluded from capex, but src/model.py '
     'turns charge_mw / discharge_mw into a BINDING C-rate constraint via gamma_ch / gamma_dis. '
     'The battery therefore gets its power rating for free (~28% of system cost). Either add a '
     'PCS cost term or stop treating charge_mw as a hard constraint.'),
]

with pd.ExcelWriter(OUT, engine='openpyxl') as w:
    pd.DataFrame(index_rows).to_excel(w, sheet_name='Index', index=False)
    pd.DataFrame({0: method}).to_excel(w, sheet_name='Method', index=False, header=False)
    for name, df in sheets.items():
        df.to_excel(w, sheet_name=name, index=False)

print(f'wrote {OUT}: {len(sheets)} technology sheets + Index + Method')

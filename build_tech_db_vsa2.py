"""
Rebuild the technology database from surface_parameter_tables_Vsa2.xlsx for one
plant size M, reproducing database_management.ipynb's averaging logic.

One change relative to the notebook, requested for the 12-run campaign: each
technology's cost surface is extended beyond the workbook's largest tabulated
size, up to the model's own capacity upper bound, holding the SPECIFIC cost
(EUR/MWh or EUR/MW) flat at the bound value -- i.e. 301 MWh costs the same per
MWh as 300 MWh, so total CAPEX continues linearly. This is the same convention
the workbook already applies below its lower validity limit (see its 'Method'
sheet: "outside the validity range the specific cost is held at the bound
value"), now applied at the upper end as well. The averaging window is
therefore the model's own [min_ratio*M, max_ratio*M] range for every category,
instead of being truncated at the last tabulated size.

Writes:
  data/tech_db/energy_storage_components_data_M<M>.xlsx
  data/tech_db/energy_storage_components_data_M<M>_melted_long.csv   <- read by the model
"""

import os
from datetime import date

import numpy as np
import pandas as pd
import yaml

TECH_SOURCE_PATH = 'data/surface_parameter_tables_Vsa2.xlsx'
OUTPUT_DIR = 'data/tech_db'

# Selectable source workbooks. Vsa4 adds Sodium-ion (Battery) and Salt cavern
# (Hydrogen Storage) and revises Li-ion LFP; everything else is identical.
TECH_SOURCES = {
    'Vsa2': 'data/surface_parameter_tables_Vsa2.xlsx',
    'Vsa4': 'data/surface_parameter_tables_Vsa4.xlsx',
    'Vsa5': 'data/surface_parameter_tables_Vsa5.xlsx',
}

OUTPUT_SHEET_NAME = {
    'Battery': 'battery_storage',
    'Hydrogen Storage': 'hydrogen_storage',
    'Electrolyzer': 'electrolyzer',
    'Fuel Cell': 'fuel_cell',
}
OUTPUT_SIZE_COLUMN = {
    'Battery': 'storage_capacity_mwh',
    'Hydrogen Storage': 'storage_capacity_mwh',
    'Electrolyzer': 'charge_mw',
    'Fuel Cell': 'discharge_mw',
}

# Explicit whitelist -- matches the original DEA-derived schema exactly.
ALLOWED_COLS = {
    'Battery': {'charge_mw', 'discharge_mw', 'capex_meur', 'fixed_om_per_mwh_annual',
                'var_om_per_mwh', 'charge_efficiency', 'discharge_efficiency',
                'roundtrip_efficiency', 'lifetime_years'},
    'Hydrogen Storage': {'charge_mw', 'discharge_mw', 'capex_meur', 'fixed_om_per_mwh_annual',
                         'var_om_per_mwh', 'charge_efficiency', 'discharge_efficiency',
                         'roundtrip_efficiency', 'lifetime_years'},
    'Electrolyzer': {'capex_meur', 'fixed_om_per_mw_annual', 'charge_efficiency', 'lifetime_years'},
    'Fuel Cell': {'capex_meur', 'fixed_om_per_mw_annual', 'var_om_per_mwh',
                  'discharge_efficiency', 'lifetime_years'},
}

# NOTE: fixed_om_per_mwh_annual is deliberately NOT renamed to
# fixed_om_per_mw_annual. In the source workbooks it is 2.0-2.5% of the
# per-MWh capex, i.e. a per-MWh-of-energy-capacity figure (see the 'Method'
# sheet), while the electrolyser/fuel-cell column of the similar name really
# is per MW. Renaming it caused loader.normalize_capacity_parameters to
# convert it a second time (multiplying by gamma), understating storage fixed
# O&M by 1/gamma -- 4x for batteries, 23x for tanks, 857x for a salt cavern.
COLUMN_RENAME = {
    'Hydrogen Storage': {'var_om_per_mwh_annual': 'var_om_per_mwh'},
}

CAPEX_COLS = {'capex_meur'}
CRATE_COLS = {'charge_mw', 'discharge_mw'}
CONSTANT_COLS = {'lifetime_years'}

# config.yaml key stem per component, used to read the capacity ratios
RATIO_KEY = {
    'Battery': 'battery',
    'Hydrogen Storage': 'hydrogen',
    'Electrolyzer': 'electrolyzer',
    'Fuel Cell': 'fuel_cell',
}


def category_bounds(config, M):
    """Model capacity bounds per component, in the component's own size unit."""
    gp = config['model_params']['general']
    return {
        cat: (gp[f'{stem}_capacity_min_ratio'] * M, gp[f'{stem}_capacity_max_ratio'] * M)
        for cat, stem in RATIO_KEY.items()
    }


def _tail_length(sizes, upper):
    """Number of synthetic grid points between the last tabulated size and `upper`."""
    hi = float(sizes.max())
    if upper <= hi:
        return 0, hi, None
    step = float(np.median(np.diff(sizes))) if len(sizes) > 1 else 1.0
    if step <= 0:
        step = 1.0
    return int(np.floor((upper - hi) / step)), hi, step


def process_technology_sheet(df, size_col, category, lo, up):
    """
    Average each parameter over the model's capacity window [lo, up], with the
    region above the workbook's last tabulated size represented by synthetic
    grid points that hold the bound row's specific values.
    """
    notes = []
    df = df.sort_values(size_col).reset_index(drop=True)
    sizes = df[size_col].astype(float)

    n_tail, hi_data, step = _tail_length(sizes, up)
    in_window = df[(sizes >= lo) & (sizes <= min(up, hi_data))]
    bound_row = df.iloc[-1]
    bound_size = float(bound_row[size_col])

    if in_window.empty and n_tail == 0:
        # The whole window sits outside the tabulated data and there is nothing
        # to extend into -- fall back to the single closest tabulated point.
        in_window = df.tail(1)
        notes.append(f"window [{lo:g}, {up:g}] outside tabulated range; used the "
                     f"single closest point ({bound_size:g}).")
    elif in_window.empty:
        notes.append(f"lower bound {lo:g} exceeds the last tabulated size "
                     f"({hi_data:g}); every point in the window is held at the "
                     f"bound value.")

    def blended_mean(values_in_window, bound_value):
        """Mean over tabulated points in the window plus n_tail held-flat points."""
        n_in = len(values_in_window)
        total_n = n_in + n_tail
        if total_n == 0:
            return None
        total = float(values_in_window.sum()) if n_in else 0.0
        return (total + n_tail * float(bound_value)) / total_n

    rename_map = COLUMN_RENAME.get(category, {})
    allowed = ALLOWED_COLS[category]

    result = {}
    for raw_col in df.columns:
        if raw_col == size_col:
            continue
        target_col = rename_map.get(raw_col, raw_col)
        if target_col not in allowed:
            continue

        if target_col in CAPEX_COLS:
            # Specific cost, held flat above the last tabulated size.
            per_unit_in = (in_window[raw_col] / in_window[size_col]) if len(in_window) else in_window[raw_col]
            result[target_col] = blended_mean(per_unit_in, bound_row[raw_col] / bound_size)

        elif target_col in CRATE_COLS:
            if category in ('Electrolyzer', 'Fuel Cell'):
                continue
            ratio_all = (df[raw_col] / df[size_col]).dropna()
            if ratio_all.empty:
                result[target_col] = None
                continue
            if (ratio_all.max() - ratio_all.min()) > 1e-6 * ratio_all.mean():
                notes.append(f"'{raw_col}' ratio not constant "
                             f"(min={ratio_all.min():.6g}, max={ratio_all.max():.6g}); averaged over the window.")
                per_unit_in = (in_window[raw_col] / in_window[size_col]) if len(in_window) else in_window[raw_col]
                result[target_col] = blended_mean(per_unit_in, bound_row[raw_col] / bound_size)
            else:
                result[target_col] = float(ratio_all.iloc[0])

        elif target_col in CONSTANT_COLS:
            vals = df[raw_col].dropna()
            if vals.empty:
                result[target_col] = None
                continue
            if (vals.max() - vals.min()) > 1e-6 * abs(vals.mean()):
                notes.append(f"'{raw_col}' not constant "
                             f"(min={vals.min():.6g}, max={vals.max():.6g}); averaged over the window.")
                result[target_col] = blended_mean(in_window[raw_col], bound_row[raw_col])
            else:
                result[target_col] = float(vals.iloc[0])

        elif pd.api.types.is_numeric_dtype(df[raw_col]):
            # O&M rates and efficiencies: already per-unit or dimensionless.
            result[target_col] = blended_mean(in_window[raw_col], bound_row[raw_col])

    window_note = (f"averaged over model window [{lo:g}, {up:g}] {size_col}: "
                   f"{len(in_window)} tabulated point(s) + {n_tail} point(s) held flat at the "
                   f"{bound_size:g} {size_col} specific value")
    return result, window_note, notes


def build(M, config, source_path=TECH_SOURCE_PATH, output_dir=OUTPUT_DIR, label=None, verbose=True):
    """Build one technology database for plant size M (MW). Returns the long-CSV path."""
    os.makedirs(output_dir, exist_ok=True)
    tag = label if label is not None else f"M{M:g}"
    xlsx_path = os.path.join(output_dir, f'energy_storage_components_data_{tag}.xlsx')
    long_path = xlsx_path.replace('.xlsx', '_melted_long.csv')

    bounds = category_bounds(config, M)
    xls = pd.ExcelFile(source_path)
    index_df = pd.read_excel(xls, sheet_name='Index')

    output_rows = {name: [] for name in OUTPUT_SHEET_NAME.values()}

    for _, idx_row in index_df.iterrows():
        component = idx_row['Component']
        technology = idx_row['Technology']
        year = idx_row['Year']
        size_col = idx_row['Size column']
        sheet_name = f"{technology}_{year}"

        if sheet_name not in xls.sheet_names:
            print(f"Warning: sheet '{sheet_name}' listed in Index but not found. Skipping.")
            continue

        df = pd.read_excel(xls, sheet_name=sheet_name)
        lo, up = bounds[component]
        result, window_note, warnings = process_technology_sheet(df, size_col, component, lo, up)
        if warnings and verbose:
            print(f"  {sheet_name}: " + " | ".join(warnings))

        row = {
            'component': component,
            'source_link': os.path.basename(source_path),
            'tech_name': technology,
            'year': year,
            'est': 'ctrl',
            'notes': f"plant size M={M:g} MW; {window_note}."
                     + (" | " + " | ".join(warnings) if warnings else ""),
            'date_added': date.today().isoformat(),
        }
        row[OUTPUT_SIZE_COLUMN[component]] = 1
        row.update(result)

        if component == 'Hydrogen Storage' and row.get('discharge_mw') is None:
            # The workbook tabulates no withdrawal rate for compressed tanks
            # (discharge_mw is blank), only the compressor-limited charge rate.
            # Substituting 0 -- as an earlier version did -- silently forbids
            # discharge whenever the kinetic limit is enforced, killing the
            # technology rather than rate-limiting it. Assume symmetry instead:
            # discharge is pressure-driven letdown and is normally at least as
            # fast as compression-limited charging, so gamma_dis = gamma_ch is
            # the conservative choice.
            row['discharge_mw'] = row.get('charge_mw', 0.0)
            row['notes'] += (" | discharge_mw: source export had no data; set equal to "
                             "charge_mw (symmetric rate assumption, conservative).")

        output_rows[OUTPUT_SHEET_NAME[component]].append(row)

    id_cols = ['component', 'source_link', 'tech_name', 'year', 'est', 'notes', 'date_added']
    with pd.ExcelWriter(xlsx_path, engine='openpyxl') as writer:
        for sheet_name, rows in output_rows.items():
            df_out = pd.DataFrame(rows)
            ordered = id_cols + [c for c in df_out.columns if c not in id_cols]
            df_out[ordered].to_excel(writer, sheet_name=sheet_name, index=False)

    # Melt to the long format the loader expects (same logic as
    # database_management.ipynb's melt cell).
    long_frames = []
    for sheet_name, rows in output_rows.items():
        df_wide = pd.DataFrame(rows)
        if df_wide.empty:
            continue
        for col in id_cols:
            if col not in df_wide.columns:
                df_wide[col] = None
        long_frames.append(df_wide.melt(id_vars=id_cols, var_name='variable', value_name='value'))

    long_df = pd.concat(long_frames, ignore_index=True).dropna(subset=['value']).drop_duplicates()
    long_df.to_csv(long_path, index=False)

    if verbose:
        print(f"✅ Tech DB for M={M:g} MW: {long_df.shape[0]} long rows -> {long_path}")
    return long_path


if __name__ == '__main__':
    import sys
    with open('config.yaml', 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    for m in (sys.argv[1:] or ['150', '100', '579', '500']):
        build(float(m), cfg)

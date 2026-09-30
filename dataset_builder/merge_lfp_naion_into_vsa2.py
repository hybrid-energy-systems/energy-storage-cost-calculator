"""
Merge the comparable LFP / sodium-ion tables into a new Vsa3 workbook.

Vsa2 is left untouched. The new LFP sheet REPLACES the old NREL-anchored one
(same sheet name); Sodium-ion is added; NMC / VRFB / Na-S are carried over
unchanged so the old pairing stays available for comparison runs.
"""
import pandas as pd

BASE = 'data/surface_parameter_tables_Vsa2.xlsx'
ADD = 'data/surface_parameter_tables_Vsa2_LFP_NaIon.xlsx'
OUT = 'data/surface_parameter_tables_Vsa3.xlsx'

base, add = pd.ExcelFile(BASE), pd.ExcelFile(ADD)
add_tech = [s for s in add.sheet_names if s not in ('Index', 'Method')]

base_idx = pd.read_excel(base, 'Index')
add_idx = pd.read_excel(add, 'Index')
idx = pd.concat([base_idx[~base_idx['Sheet'].isin(add_tech)], add_idx], ignore_index=True)

method = pd.concat([
    pd.read_excel(base, 'Method', header=None),
    pd.DataFrame({0: ['', '=== LFP / sodium-ion re-anchor (see build_lfp_naion_tables.py) ===']}),
    pd.read_excel(add, 'Method', header=None),
], ignore_index=True)

with pd.ExcelWriter(OUT, engine='openpyxl') as w:
    idx.to_excel(w, sheet_name='Index', index=False)
    method.to_excel(w, sheet_name='Method', index=False, header=False)
    for s in base.sheet_names:
        if s in ('Index', 'Method') or s in add_tech:
            continue
        pd.read_excel(base, s).to_excel(w, sheet_name=s, index=False)
    for s in add_tech:
        pd.read_excel(add, s).to_excel(w, sheet_name=s, index=False)

print(f'wrote {OUT}')
print(f'  replaced : {[s for s in add_tech if s in base.sheet_names]}')
print(f'  added    : {[s for s in add_tech if s not in base.sheet_names]}')

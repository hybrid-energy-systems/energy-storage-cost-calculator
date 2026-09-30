"""Solve ONE epsilon point, optionally with the tightened hydrogen big-M."""
import argparse, time
from pyomo.environ import value, SolverStatus, TerminationCondition
import run_pareto as R, build_tech_db_vsa2 as B
from src.loader import *
from src.model import build_model

ap = argparse.ArgumentParser()
ap.add_argument('target'); ap.add_argument('--epsilon', type=float, required=True)
ap.add_argument('--data-version', dest='version', default='v2')
ap.add_argument('--dataset-tag', default='2030-2050_actual')
ap.add_argument('--config', dest='config_path', default='config_Vsa5_kin.yaml')
ap.add_argument('--mip-gap', type=float, default=1e-3)
ap.add_argument('--time-limit', type=float, default=1200)
a = ap.parse_args()

site_key, year = a.target.split(':'); year = int(year)
cfg = R.load_config(a.config_path)
s = R.site_paths(site_key, a.version, a.dataset_tag)
M, farm = R.plant_capacity(s['scenario'], s['area'], year)
db = B.build(M, cfg, source_path=B.TECH_SOURCES['Vsa5'], label=f"M{M:g}_Vsa5", verbose=False)
e, pi, scen, ld, lu, ldw, cap = load_combined_scenario_price_data(s['scenario'], year=year, area=s['area'])
tech = load_technology_data_from_db(db, R.retarget_tech_years(cfg, year))
gp = cfg['model_params']['general']; gp['producer_capacity'] = cap
for t in ['battery', 'hydrogen', 'electrolyzer', 'fuel_cell']:
    gp[f'{t}_capacity_min'] = gp[f'{t}_capacity_min_ratio'] * cap
    gp[f'{t}_capacity_max'] = gp[f'{t}_capacity_max_ratio'] * cap
seq, _ = load_day_to_cluster_mapping(s['mapping'], year=year, area=s['area'])
pi, _ = R.corrected_pi(pi, s['scenario'], s['area'], year, seq)
m = build_model(e, pi, scen, tech, cfg, ld, lu, ldw, seq)
m.epsilon_capex.set_value(a.epsilon)

solver = R.make_solver('gurobi_ampl', mip_gap=a.mip_gap, time_limit=a.time_limit)
solver.options['outlev'] = 1
t0 = time.time(); res = solver.solve(m, tee=True); secs = time.time() - t0
tc = res.solver.termination_condition
ok = tc in (TerminationCondition.optimal, TerminationCondition.feasible)
print(f"\n  eps={a.epsilon:,.0f}  ->  {tc}  in {secs:,.0f}s")
if ok:
    prof = value(m.objective) - value(m.augmentation_weight) * value(m.s_slack)
    sn = R.snapshot(m)
    print(f"  profit {prof/1e6:,.3f} M EUR/yr | battery {sn['battery_capacity_mwh']:,.0f} MWh | "
          f"{sn['Hydrogen']} {sn['h2_capacity_mwh']:,.0f} MWh")

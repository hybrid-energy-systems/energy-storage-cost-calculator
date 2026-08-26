from src.loader import load_technology_data_from_db
import yaml

with open('config.yaml') as f:
    config = yaml.safe_load(f)

tech_data = load_technology_data_from_db(
    config['paths']['tech_database'],
    config['experiment']['technologies_to_optimize']
)

print("\n=== Checking all 12 technologies loaded ===\n")

expected = {
    'Battery': ['Lithium-ion LFP', 'Lithium-ion NMC', 'Lead-acid', 'Vanadium RFB', 'Na-S'],
    'Hydrogen Storage': ['LOHC', 'Compressed H2 tanks', 'Caverns'],
    'Fuel Cell': ['pemfc', 'mcfc'],
    'Electrolyzer': ['aec', 'pemec', 'soec'],
}

all_ok = True
for component, tech_list in expected.items():
    print(f"--- {component} ---")
    for tech in tech_list:
        if tech not in tech_data.get(component, {}):
            print(f"  ❌ MISSING: {tech}")
            all_ok = False
            continue
        params = tech_data[component][tech]
        has_gamma = 'gamma_ch' in params and 'gamma_dis' in params
        has_capex_norm = 'c_cap_normalized' in params
        capex = params.get('capex_meur', params.get('c_cap_normalized', '?'))
        print(f"  ✅ {tech}: capex_meur={capex}, "
              f"gamma_ch={params.get('gamma_ch', 'N/A (not normalized)')}, "
              f"gamma_dis={params.get('gamma_dis', 'N/A (not normalized)')}, "
              f"lifetime={params.get('lifetime_years', '?')}")

print("\n" + ("✅ All 13 technologies loaded successfully." if all_ok else "❌ Some technologies are MISSING -- check names/years in config.yaml against the CSV."))
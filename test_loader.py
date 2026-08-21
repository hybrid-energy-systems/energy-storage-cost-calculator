from src.loader import load_technology_data_from_db
import yaml

with open('config.yaml') as f:
    config = yaml.safe_load(f)

tech_data = load_technology_data_from_db(
    config['paths']['tech_database'],
    config['experiment']['technologies_to_optimize']
)

print("=== Battery: Lithium-ion ===")
print(tech_data['Battery']['Lithium-ion'])

print("\n=== Hydrogen Storage: LOHC ===")
print(tech_data['Hydrogen Storage']['LOHC'])

print("\n=== Electrolyzer: ael ===")
print(tech_data['Electrolyzer']['ael'])

print("\n=== Hydrogen Storage: Compressed H2 tanks ===")
print(tech_data['Hydrogen Storage']['Compressed H2 tanks'])
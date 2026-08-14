from pyomo.environ import *


def build_model(e_data, pi_data, scenarios, tech_data, config):
    """
    Builds the Pyomo ConcreteModel for hybrid energy system optimization.

    Battery uses continuous capacity sizing (Cap_batt [MWh]) with per-MWh
    normalized parameters. The product select_battery[b] * Cap_batt is
    linearized via z_cap_batt[b] using the standard Big-M pattern.

    Hydrogen Storage, Fuel Cell, and Electrolyzer use raw parameters with
    fixed-size binary selection (select * param = linear, no capacity var).
    """

    # ==========================================================================
    # 1. MODEL INITIALIZATION
    # ==========================================================================
    model = ConcreteModel("HybridEnergySystemOptimization")

    # ==========================================================================
    # 2. SETS
    # ==========================================================================
    num_time_steps = len(list(e_data.keys())) // len(scenarios)
    model.t = RangeSet(0, num_time_steps - 1)
    model.w = Set(initialize=scenarios)

    model.battery_options      = Set(initialize=tech_data.get('Battery', {}).keys())
    model.hydrogen_options     = Set(initialize=tech_data.get('Hydrogen Storage', {}).keys())
    model.fuel_cell_options    = Set(initialize=tech_data.get('Fuel Cell', {}).keys())
    model.electrolyzer_options = Set(initialize=tech_data.get('Electrolyzer', {}).keys())

    # ==========================================================================
    # 3. SCALAR PARAMETERS
    # ==========================================================================
    model.lambdaD  = Param(initialize=config['model_params']['market']['lambda_d'])
    model.lambdaUP = Param(initialize=config['model_params']['market']['lambda_up'])
    model.lambdaDW = Param(initialize=config['model_params']['market']['lambda_dw'])
    model.Emax     = Param(initialize=config['model_params']['general']['producer_capacity'])
    model.r        = Param(initialize=config['model_params']['general']['discount_rate'])

    model.e  = Param(model.t, model.w, initialize=e_data)
    model.pi = Param(model.t, model.w, initialize=pi_data)

    # Battery capacity upper bound (Big-M for z_cap_batt linearization)
    CAP_BATT_MAX = config['model_params']['capacity_bounds']['battery_max_mwh']

    # ==========================================================================
    # 4. TECHNOLOGY PARAMETERS
    # ==========================================================================

    # -- Battery (per MWh of storage capacity, normalized by loader) --
    model.battery_capex_per_mwh = Param(model.battery_options,
        initialize={b: tech_data['Battery'][b]['capex_per_mwh']    for b in model.battery_options})
    model.battery_c_rate_charge = Param(model.battery_options,
        initialize={b: tech_data['Battery'][b]['c_rate_charge']     for b in model.battery_options})
    model.battery_c_rate_discharge = Param(model.battery_options,
        initialize={b: tech_data['Battery'][b]['c_rate_discharge']  for b in model.battery_options})
    model.battery_fixed_om_per_mwh = Param(model.battery_options,
        initialize={b: tech_data['Battery'][b]['fixed_om_per_mwh']  for b in model.battery_options})
    model.battery_variable_om = Param(model.battery_options,
        initialize={b: tech_data['Battery'][b].get('var_om_per_mwh', 0) for b in model.battery_options})
    model.battery_charge_efficiency = Param(model.battery_options,
        initialize={b: tech_data['Battery'][b]['charge_efficiency'] for b in model.battery_options})
    model.battery_discharge_efficiency = Param(model.battery_options,
        initialize={b: tech_data['Battery'][b]['discharge_efficiency'] for b in model.battery_options})
    model.battery_lifetime = Param(model.battery_options,
        initialize={b: tech_data['Battery'][b]['lifetime_years']    for b in model.battery_options})

    # -- Hydrogen Storage (raw parameters) --
    model.h2_capex = Param(model.hydrogen_options,
        initialize={h: tech_data['Hydrogen Storage'][h]['capex_meur'] * 1e6      for h in model.hydrogen_options})
    # Per MWh of storage capacity, not per MW: that is the basis ENS.DK publishes hydrogen O&M on
    # (see ENSDK_OM_SCALE in hydrogen_storage_surface.py), so it scales with the store, not its power.
    model.h2_fixed_om = Param(model.hydrogen_options,
        initialize={h: tech_data['Hydrogen Storage'][h]['fixed_om_per_mwh_annual'] for h in model.hydrogen_options})
    # Also annual per MWh of capacity, not a throughput rate: ENS.DK gives hydrogen-storage O&M only
    # as %-of-CAPEX per year (LOHC note H, "Variable O&M is treated as 1% of CAPEX"). There is no
    # throughput-based O&M figure in the catalogue, so cycling the store harder costs nothing here.
    model.h2_variable_om = Param(model.hydrogen_options,
        initialize={h: tech_data['Hydrogen Storage'][h].get('var_om_per_mwh_annual', 0) for h in model.hydrogen_options})
    model.h2_charge_efficiency = Param(model.hydrogen_options,
        initialize={h: tech_data['Hydrogen Storage'][h]['charge_efficiency']      for h in model.hydrogen_options})
    model.h2_discharge_efficiency = Param(model.hydrogen_options,
        initialize={h: tech_data['Hydrogen Storage'][h]['discharge_efficiency']   for h in model.hydrogen_options})
    model.h2_lifetime = Param(model.hydrogen_options,
        initialize={h: tech_data['Hydrogen Storage'][h]['lifetime_years']         for h in model.hydrogen_options})
    model.h2_storage_capacity = Param(model.hydrogen_options,
        initialize={h: tech_data['Hydrogen Storage'][h]['storage_capacity_mwh']  for h in model.hydrogen_options})
    model.h2_charge_power = Param(model.hydrogen_options,
        initialize={h: tech_data['Hydrogen Storage'][h]['charge_mw']             for h in model.hydrogen_options})
    model.h2_discharge_power = Param(model.hydrogen_options,
        initialize={h: tech_data['Hydrogen Storage'][h]['discharge_mw']          for h in model.hydrogen_options})

    # -- Fuel Cell (raw parameters) --
    model.fc_capex = Param(model.fuel_cell_options,
        initialize={fc: tech_data['Fuel Cell'][fc]['capex_meur'] * 1e6      for fc in model.fuel_cell_options})
    model.fc_fixed_om = Param(model.fuel_cell_options,
        initialize={fc: tech_data['Fuel Cell'][fc]['fixed_om_per_mw_annual'] for fc in model.fuel_cell_options})
    model.fc_efficiency = Param(model.fuel_cell_options,
        initialize={fc: tech_data['Fuel Cell'][fc]['discharge_efficiency']   for fc in model.fuel_cell_options})
    model.fc_power = Param(model.fuel_cell_options,
        initialize={fc: tech_data['Fuel Cell'][fc]['discharge_mw']          for fc in model.fuel_cell_options})
    model.fc_lifetime = Param(model.fuel_cell_options,
        initialize={fc: tech_data['Fuel Cell'][fc]['lifetime_years']        for fc in model.fuel_cell_options})

    # -- Electrolyzer (raw parameters) --
    model.el_capex = Param(model.electrolyzer_options,
        initialize={e: tech_data['Electrolyzer'][e]['capex_meur'] * 1e6      for e in model.electrolyzer_options})
    model.el_fixed_om = Param(model.electrolyzer_options,
        initialize={e: tech_data['Electrolyzer'][e]['fixed_om_per_mw_annual'] for e in model.electrolyzer_options})
    model.el_efficiency = Param(model.electrolyzer_options,
        initialize={e: tech_data['Electrolyzer'][e]['charge_efficiency']      for e in model.electrolyzer_options})
    model.el_power = Param(model.electrolyzer_options,
        initialize={e: tech_data['Electrolyzer'][e]['charge_mw']             for e in model.electrolyzer_options})
    model.el_lifetime = Param(model.electrolyzer_options,
        initialize={e: tech_data['Electrolyzer'][e]['lifetime_years']        for e in model.electrolyzer_options})

    # ==========================================================================
    # 5. CAPITAL RECOVERY FACTORS
    # ==========================================================================
    def crf(r, n):
        return (r * (1 + r)**n) / ((1 + r)**n - 1)

    model.CRF_batt = Param(model.battery_options,
        initialize={b: crf(model.r, model.battery_lifetime[b]) for b in model.battery_options})
    model.CRF_h2   = Param(model.hydrogen_options,
        initialize={h: crf(model.r, model.h2_lifetime[h])      for h in model.hydrogen_options})
    model.CRF_fc   = Param(model.fuel_cell_options,
        initialize={fc: crf(model.r, model.fc_lifetime[fc])    for fc in model.fuel_cell_options})
    model.CRF_el   = Param(model.electrolyzer_options,
        initialize={e: crf(model.r, model.el_lifetime[e])      for e in model.electrolyzer_options})

    # ==========================================================================
    # 6. VARIABLE BOUNDS (Big-M values)
    # ==========================================================================

    # Battery: bounds from c_rate × CAP_BATT_MAX
    max_c_rate_ch  = max(model.battery_c_rate_charge[b]    for b in model.battery_options)
    max_c_rate_dis = max(model.battery_c_rate_discharge[b] for b in model.battery_options)
    MAX_ECHARGE    = max_c_rate_ch  * CAP_BATT_MAX
    MAX_EDISCHARGE = max_c_rate_dis * CAP_BATT_MAX

    # H2, FC, EL: bounds from max raw parameter values
    max_h2_storage = max(model.h2_storage_capacity[h] for h in model.hydrogen_options)
    max_h2_produce = max(
        max(model.el_efficiency[e] * model.el_power[e] for e in model.electrolyzer_options),
        max(model.h2_charge_power[h]                   for h in model.hydrogen_options)
    )
    max_h2_use = max(
        max((1 / model.fc_efficiency[fc]) * model.fc_power[fc] for fc in model.fuel_cell_options),
        max(model.h2_discharge_power[h]                        for h in model.hydrogen_options)
    )

    # ==========================================================================
    # 7. DECISION VARIABLES
    # ==========================================================================

    # -- Binary technology selection --
    model.select_battery      = Var(model.battery_options,      domain=Binary)
    model.select_hydrogen     = Var(model.hydrogen_options,     domain=Binary)
    model.select_electrolyzer = Var(model.electrolyzer_options, domain=Binary)
    model.select_fuel_cell    = Var(model.fuel_cell_options,    domain=Binary)

    # -- Continuous battery capacity sizing --
    model.Cap_batt   = Var(domain=NonNegativeReals, bounds=(0, CAP_BATT_MAX),
                           doc="Battery storage capacity [MWh]")
    # Linearization variable: z_cap_batt[b] = select_battery[b] * Cap_batt
    model.z_cap_batt = Var(model.battery_options, domain=NonNegativeReals,
                           bounds=(0, CAP_BATT_MAX))

    # -- Market / operational variables --
    model.EP  = Var(initialize=0)
    model.eD  = Var(model.t, domain=NonNegativeReals, bounds=(0, model.Emax))
    model.eUP = Var(model.t, model.w, bounds=lambda m, t, w: (-m.Emax, 0))
    model.eDW = Var(model.t, model.w, bounds=lambda m, t, w: (0, m.Emax))

    model.SOC        = Var(model.t, model.w, bounds=(0, CAP_BATT_MAX))
    model.Echarge    = Var(model.t, model.w, bounds=(0, MAX_ECHARGE))
    model.Edischarge = Var(model.t, model.w, bounds=(0, MAX_EDISCHARGE))

    model.Hstored   = Var(model.t, model.w, bounds=(0, max_h2_storage))
    model.Hproduced = Var(model.t, model.w, bounds=(0, max_h2_produce))
    model.Hused     = Var(model.t, model.w, bounds=(0, max_h2_use))

    # -- Auxiliary linearization for per-technology split --
    model.z_charge    = Var(model.battery_options,      model.t, model.w, domain=NonNegativeReals)
    model.z_discharge = Var(model.battery_options,      model.t, model.w, domain=NonNegativeReals)
    model.z_produced  = Var(model.hydrogen_options,     model.t, model.w, domain=NonNegativeReals)
    model.z_used      = Var(model.hydrogen_options,     model.t, model.w, domain=NonNegativeReals)
    model.z_el_in     = Var(model.electrolyzer_options, model.t, model.w, domain=NonNegativeReals)
    model.z_fc_out    = Var(model.fuel_cell_options,    model.t, model.w, domain=NonNegativeReals)

    # Mutual exclusivity helpers
    model.y_bat_ch = Var(model.t, model.w, domain=Binary)
    model.y_h2_ch  = Var(model.t, model.w, domain=Binary)

    # ==========================================================================
    # 8. EXPRESSIONS
    # ==========================================================================

    # Battery: effective capacity = sum(z_cap_batt) = Cap_batt when one is selected
    model.effective_battery_capacity = Expression(
        rule=lambda m: sum(m.z_cap_batt[b] for b in m.battery_options))

    # H2: effective capacity from selected raw technology (binary × param = linear)
    model.effective_hydrogen_capacity = Expression(
        rule=lambda m: sum(m.select_hydrogen[h] * m.h2_storage_capacity[h] for h in m.hydrogen_options))

    # SOC bounds scale with selected battery capacity
    model.SOC_initial = Expression(expr=0.1 * model.effective_battery_capacity)
    model.SOC_min     = Expression(expr=0.1 * model.effective_battery_capacity)
    model.SOC_max     = Expression(expr=0.9 * model.effective_battery_capacity)

    # H2 storage bounds from selected H2 technology
    model.Hstored_initial = Expression(expr=0.5 * model.effective_hydrogen_capacity)
    model.Hstored_min     = Expression(expr=0.1 * model.effective_hydrogen_capacity)
    model.Hstored_max     = Expression(expr=0.9 * model.effective_hydrogen_capacity)

    # Battery power limits: c_rate × z_cap_batt (parameter × variable = linear)
    model.effective_Pcharge_max    = Expression(
        rule=lambda m: sum(m.battery_c_rate_charge[b]    * m.z_cap_batt[b] for b in m.battery_options))
    model.effective_Pdischarge_max = Expression(
        rule=lambda m: sum(m.battery_c_rate_discharge[b] * m.z_cap_batt[b] for b in m.battery_options))

    # H2/EL/FC power limits (binary × param = linear)
    model.effective_storage_in_max  = Expression(
        rule=lambda m: sum(m.select_hydrogen[h] * m.h2_charge_power[h]    for h in m.hydrogen_options))
    model.effective_storage_out_max = Expression(
        rule=lambda m: sum(m.select_hydrogen[h] * m.h2_discharge_power[h] for h in m.hydrogen_options))
    model.effective_el_h2_max = Expression(
        rule=lambda m: sum(m.select_electrolyzer[e] * m.el_efficiency[e] * m.el_power[e]
                           for e in m.electrolyzer_options))
    model.effective_fc_cap = Expression(
        rule=lambda m: sum(m.select_fuel_cell[fc] * m.fc_power[fc] for fc in m.fuel_cell_options))

    # ==========================================================================
    # 9. COST EXPRESSIONS
    # ==========================================================================

    def Cbattery_rule(m):
        annualized_capex = sum(
            m.battery_capex_per_mwh[b] * m.CRF_batt[b] * m.z_cap_batt[b]
            for b in m.battery_options)
        fixed_om = sum(
            m.battery_fixed_om_per_mwh[b] * m.z_cap_batt[b]
            for b in m.battery_options)
        variable_om = sum(
            m.pi[t, w] * sum(m.battery_variable_om[b] * m.z_discharge[b, t, w]
                             for b in m.battery_options)
            for t in m.t for w in m.w) * 365
        return annualized_capex + fixed_om + variable_om
    model.Cbattery = Expression(rule=Cbattery_rule)

    def Chydrogen_rule(m):
        annualized_capex = sum(
            m.select_hydrogen[h] * m.h2_capex[h] * m.CRF_h2[h]
            for h in m.hydrogen_options)
        # Both O&M terms are annual charges on the store's size (see h2_fixed_om / h2_variable_om),
        # so they are summed here rather than one of them being billed against throughput.
        annual_om = sum(
            m.select_hydrogen[h] * (m.h2_fixed_om[h] + m.h2_variable_om[h]) * m.h2_storage_capacity[h]
            for h in m.hydrogen_options)
        return annualized_capex + annual_om
    model.Chydrogen = Expression(rule=Chydrogen_rule)

    def Celectrolyzer_rule(m):
        annualized_capex = sum(
            m.select_electrolyzer[e] * m.el_capex[e] * m.CRF_el[e]
            for e in m.electrolyzer_options)
        fixed_om = sum(
            m.select_electrolyzer[e] * m.el_fixed_om[e] * m.el_power[e]
            for e in m.electrolyzer_options)
        return annualized_capex + fixed_om
    model.Celectrolyzer = Expression(rule=Celectrolyzer_rule)

    def Cfuel_cell_rule(m):
        annualized_capex = sum(
            m.select_fuel_cell[fc] * m.fc_capex[fc] * m.CRF_fc[fc]
            for fc in m.fuel_cell_options)
        fixed_om = sum(
            m.select_fuel_cell[fc] * m.fc_fixed_om[fc] * m.fc_power[fc]
            for fc in m.fuel_cell_options)
        return annualized_capex + fixed_om
    model.Cfuel_cell = Expression(rule=Cfuel_cell_rule)

    def Etotal_rule(m):
        battery_discharge = sum(m.pi[t, w] * m.Edischarge[t, w] for t in m.t for w in m.w)
        fuel_cell_output  = sum(
            m.pi[t, w] * sum(m.z_fc_out[fc, t, w] for fc in m.fuel_cell_options)
            for t in m.t for w in m.w)
        return (battery_discharge + fuel_cell_output) * 365
    model.Etotal = Expression(rule=Etotal_rule)

    # ==========================================================================
    # 10. CONSTRAINTS
    # ==========================================================================

    # -- Select exactly one technology per component --
    model.one_battery      = Constraint(
        rule=lambda m: sum(m.select_battery[b]      for b in m.battery_options)      == 1)
    model.one_hydrogen     = Constraint(
        rule=lambda m: sum(m.select_hydrogen[h]     for h in m.hydrogen_options)     == 1)
    model.one_electrolyzer = Constraint(
        rule=lambda m: sum(m.select_electrolyzer[e] for e in m.electrolyzer_options) == 1)
    model.one_fuel_cell    = Constraint(
        rule=lambda m: sum(m.select_fuel_cell[fc]   for fc in m.fuel_cell_options)   == 1)

    # -- Big-M linearization: z_cap_batt[b] = select_battery[b] * Cap_batt --
    def z_cap_ub_sel(m, b): return m.z_cap_batt[b] <= CAP_BATT_MAX * m.select_battery[b]
    def z_cap_ub_cap(m, b): return m.z_cap_batt[b] <= m.Cap_batt
    def z_cap_lb_cap(m, b): return m.z_cap_batt[b] >= m.Cap_batt - CAP_BATT_MAX * (1 - m.select_battery[b])
    model.z_cap_batt_ub_sel = Constraint(model.battery_options, rule=z_cap_ub_sel)
    model.z_cap_batt_ub_cap = Constraint(model.battery_options, rule=z_cap_ub_cap)
    model.z_cap_batt_lb_cap = Constraint(model.battery_options, rule=z_cap_lb_cap)

    # -- Battery charge/discharge linearization: z_charge[b,t,w] = select[b] * Echarge[t,w] --
    U_ch  = MAX_ECHARGE
    U_dis = MAX_EDISCHARGE

    def z_ch_ub_sel(m, b, t, w):  return m.z_charge[b, t, w] <= U_ch * m.select_battery[b]
    def z_ch_ub_x(m, b, t, w):   return m.z_charge[b, t, w] <= m.Echarge[t, w]
    def z_ch_lb(m, b, t, w):     return m.z_charge[b, t, w] >= m.Echarge[t, w] - U_ch * (1 - m.select_battery[b])
    model.z_charge_ub_sel = Constraint(model.battery_options, model.t, model.w, rule=z_ch_ub_sel)
    model.z_charge_ub_x   = Constraint(model.battery_options, model.t, model.w, rule=z_ch_ub_x)
    model.z_charge_lb     = Constraint(model.battery_options, model.t, model.w, rule=z_ch_lb)

    def z_dis_ub_sel(m, b, t, w): return m.z_discharge[b, t, w] <= U_dis * m.select_battery[b]
    def z_dis_ub_x(m, b, t, w):  return m.z_discharge[b, t, w] <= m.Edischarge[t, w]
    def z_dis_lb(m, b, t, w):    return m.z_discharge[b, t, w] >= m.Edischarge[t, w] - U_dis * (1 - m.select_battery[b])
    model.z_discharge_ub_sel = Constraint(model.battery_options, model.t, model.w, rule=z_dis_ub_sel)
    model.z_discharge_ub_x   = Constraint(model.battery_options, model.t, model.w, rule=z_dis_ub_x)
    model.z_discharge_lb     = Constraint(model.battery_options, model.t, model.w, rule=z_dis_lb)

    # -- Hydrogen produced/used linearization --
    U_prod = max_h2_produce
    U_used = max_h2_use

    def z_prod_ub_sel(m, h, t, w): return m.z_produced[h, t, w] <= U_prod * m.select_hydrogen[h]
    def z_prod_ub_x(m, h, t, w):  return m.z_produced[h, t, w] <= m.Hproduced[t, w]
    def z_prod_lb(m, h, t, w):    return m.z_produced[h, t, w] >= m.Hproduced[t, w] - U_prod * (1 - m.select_hydrogen[h])
    model.z_produced_ub_sel = Constraint(model.hydrogen_options, model.t, model.w, rule=z_prod_ub_sel)
    model.z_produced_ub_x   = Constraint(model.hydrogen_options, model.t, model.w, rule=z_prod_ub_x)
    model.z_produced_lb     = Constraint(model.hydrogen_options, model.t, model.w, rule=z_prod_lb)

    def z_used_ub_sel(m, h, t, w): return m.z_used[h, t, w] <= U_used * m.select_hydrogen[h]
    def z_used_ub_x(m, h, t, w):  return m.z_used[h, t, w] <= m.Hused[t, w]
    def z_used_lb(m, h, t, w):    return m.z_used[h, t, w] >= m.Hused[t, w] - U_used * (1 - m.select_hydrogen[h])
    model.z_used_ub_sel = Constraint(model.hydrogen_options, model.t, model.w, rule=z_used_ub_sel)
    model.z_used_ub_x   = Constraint(model.hydrogen_options, model.t, model.w, rule=z_used_ub_x)
    model.z_used_lb     = Constraint(model.hydrogen_options, model.t, model.w, rule=z_used_lb)

    # -- Electrolyzer: z_el_in[e,t,w] = select[e] * (Hproduced / efficiency) --
    # The `* select` on the upper bound is what forces a non-selected electrolyzer's z to zero;
    # without it the other two bounds go slack at select=0 and leave z free up to el_power.
    def z_el_ub(m, e, t, w):
        return m.z_el_in[e, t, w] <= m.el_power[e] * m.select_electrolyzer[e]
    def z_el_lb(m, e, t, w):
        return m.z_el_in[e, t, w] >= m.Hproduced[t, w] / m.el_efficiency[e] \
               - m.el_power[e] * (1 - m.select_electrolyzer[e])
    def z_el_ub2(m, e, t, w):
        return m.z_el_in[e, t, w] <= m.Hproduced[t, w] / m.el_efficiency[e] \
               + m.el_power[e] * (1 - m.select_electrolyzer[e])
    model.z_el_in_ub  = Constraint(model.electrolyzer_options, model.t, model.w, rule=z_el_ub)
    model.z_el_in_lb  = Constraint(model.electrolyzer_options, model.t, model.w, rule=z_el_lb)
    model.z_el_in_ub2 = Constraint(model.electrolyzer_options, model.t, model.w, rule=z_el_ub2)

    # -- Fuel cell: z_fc_out[fc,t,w] = select[fc] * (Hused * efficiency) --
    # As above: without the `* select`, a non-selected fuel cell's z_fc_out stays free up to
    # fc_power, and since it enters both the energy balance and Etotal it can supply energy from
    # nothing. Dormant with a single fuel-cell option, live from two upwards.
    def z_fc_ub(m, fc, t, w):
        return m.z_fc_out[fc, t, w] <= m.fc_power[fc] * m.select_fuel_cell[fc]
    def z_fc_lb(m, fc, t, w):
        return m.z_fc_out[fc, t, w] >= m.Hused[t, w] * m.fc_efficiency[fc] \
               - m.fc_power[fc] * (1 - m.select_fuel_cell[fc])
    def z_fc_ub2(m, fc, t, w):
        return m.z_fc_out[fc, t, w] <= m.Hused[t, w] * m.fc_efficiency[fc] \
               + m.fc_power[fc] * (1 - m.select_fuel_cell[fc])
    model.z_fc_out_ub  = Constraint(model.fuel_cell_options, model.t, model.w, rule=z_fc_ub)
    model.z_fc_out_lb  = Constraint(model.fuel_cell_options, model.t, model.w, rule=z_fc_lb)
    model.z_fc_out_ub2 = Constraint(model.fuel_cell_options, model.t, model.w, rule=z_fc_ub2)

    # -- Energy balance --
    def regulation_rule(m, t, w):
        return (
            m.eUP[t, w] + m.eDW[t, w]
            == m.e[t, w]
               - m.eD[t]
               - m.Echarge[t, w]
               + m.Edischarge[t, w]
               - sum(m.z_el_in[e, t, w]   for e in m.electrolyzer_options)
               + sum(m.z_fc_out[fc, t, w] for fc in m.fuel_cell_options)
        )
    model.energy_balance = Constraint(model.t, model.w, rule=regulation_rule)

    # -- Battery SOC dynamics --
    def soc_dynamics_rule(m, t, w):
        charge_term    = sum(m.battery_charge_efficiency[b]        * m.z_charge[b, t, w]    for b in m.battery_options)
        discharge_term = sum((1 / m.battery_discharge_efficiency[b]) * m.z_discharge[b, t, w] for b in m.battery_options)
        if t == m.t.first():
            return m.SOC[t, w] == m.SOC_initial + charge_term - discharge_term
        return m.SOC[t, w] == m.SOC[t - 1, w] + charge_term - discharge_term
    model.soc_dynamics    = Constraint(model.t, model.w, rule=soc_dynamics_rule)
    model.soc_lower       = Constraint(model.t, model.w, rule=lambda m, t, w: m.SOC[t, w] >= m.SOC_min)
    model.soc_upper       = Constraint(model.t, model.w, rule=lambda m, t, w: m.SOC[t, w] <= m.SOC_max)
    model.charge_limit    = Constraint(model.t, model.w, rule=lambda m, t, w: m.Echarge[t, w]    <= m.effective_Pcharge_max)
    model.discharge_limit = Constraint(model.t, model.w, rule=lambda m, t, w: m.Edischarge[t, w] <= m.effective_Pdischarge_max)

    # -- Hydrogen storage dynamics --
    def hydrogen_dynamics_rule(m, t, w):
        prod_term = sum(m.h2_charge_efficiency[h]          * m.z_produced[h, t, w] for h in m.hydrogen_options)
        used_term = sum((1 / m.h2_discharge_efficiency[h]) * m.z_used[h, t, w]     for h in m.hydrogen_options)
        if t == m.t.first():
            return m.Hstored[t, w] == m.Hstored_initial + prod_term - used_term
        return m.Hstored[t, w] == m.Hstored[t - 1, w] + prod_term - used_term
    model.hydrogen_dynamics = Constraint(model.t, model.w, rule=hydrogen_dynamics_rule)
    model.h2_lower = Constraint(model.t, model.w, rule=lambda m, t, w: m.Hstored[t, w] >= m.Hstored_min)
    model.h2_upper = Constraint(model.t, model.w, rule=lambda m, t, w: m.Hstored[t, w] <= m.Hstored_max)

    # -- Electrolyzer & fuel cell power limits --
    model.el_limit_device  = Constraint(model.t, model.w,
        rule=lambda m, t, w: m.Hproduced[t, w] <= m.effective_el_h2_max)
    model.el_limit_storage = Constraint(model.t, model.w,
        rule=lambda m, t, w: m.Hproduced[t, w] <= m.effective_storage_in_max)
    model.fc_limit_device  = Constraint(model.t, model.w,
        rule=lambda m, t, w: m.Hused[t, w] <= m.effective_fc_cap)
    model.fc_limit_storage = Constraint(model.t, model.w,
        rule=lambda m, t, w: m.Hused[t, w] <= m.effective_storage_out_max)

    # -- Mutual exclusivity (no simultaneous charge + discharge) --
    model.bat_ch_only  = Constraint(model.t, model.w,
        rule=lambda m, t, w: m.Echarge[t, w]    <= U_ch   * m.y_bat_ch[t, w])
    model.bat_dis_only = Constraint(model.t, model.w,
        rule=lambda m, t, w: m.Edischarge[t, w] <= U_dis  * (1 - m.y_bat_ch[t, w]))
    model.h2_prod_only = Constraint(model.t, model.w,
        rule=lambda m, t, w: m.Hproduced[t, w]  <= U_prod * m.y_h2_ch[t, w])
    model.h2_used_only = Constraint(model.t, model.w,
        rule=lambda m, t, w: m.Hused[t, w]      <= U_used * (1 - m.y_h2_ch[t, w]))

    # -- LCOS epsilon constraint (used by epsilon-constraint Pareto loop) --
    model.epsilon_LCOS = Param(initialize=1e6, mutable=True)

    def LCOS_linear_constraint_rule(m):
        total_cost = m.Cbattery + m.Chydrogen + m.Celectrolyzer + m.Cfuel_cell
        return total_cost <= m.epsilon_LCOS * m.Etotal
    model.LCOS_linear_constraint = Constraint(rule=LCOS_linear_constraint_rule)

    # ==========================================================================
    # 11. OBJECTIVE
    # ==========================================================================
    def profit_rule(m):
        return sum(
            m.pi[t, w] * (
                m.lambdaD  * m.eD[t] +
                m.lambdaUP * m.eUP[t, w] +
                m.lambdaDW * m.eDW[t, w]
            )
            for t in m.t for w in m.w
        ) * 365

    model.objective = Objective(rule=profit_rule, sense=maximize)

    print("✅ Full model structure with parameters, variables, and constraints has been built.")
    return model

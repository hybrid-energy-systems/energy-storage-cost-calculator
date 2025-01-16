import pandas as pd
from cleaner.cleaner import pivot_wide_to_long
from loader.loader import load_trim_based_sheet
from analyzer.calculator import sum_discounted_years

class LCOECalculator:
    def __init__(self, file_path,  **kwargs):
        self.file_path = file_path
    
    def load_data(self, **kwargs):
        """
        Abstract method for loading and potentially cleaning the data.
        Subclasses can use additional arguments (kwargs) to load data differently.
        """
        raise NotImplementedError("Subclasses should implement this method")
    
    def get_variable(self, variable_name):
        """
        Abstract method for retrieving variables.
        Subclasses implement this method according to the database-specific structure.
        """
        raise NotImplementedError("Subclasses should implement this method")


class DatabaseDanish(LCOECalculator):
    def __init__(self, file_path, sheet, col_end, row_end, year, est, discount_rate = 0.05,  **kwargs):
        """
        Accepts additional parameters (row_start, row_end) in the constructor.
        """

        self.year = year
        self.est = est
        self.discount_rate = discount_rate
        
        # Call the base class constructor with file_path
        super().__init__(file_path, **kwargs)

        # Load the data using subclass-specific parameters
        self.data = self.load_data(sheet, col_end, row_end)    
        
    def load_data(self, sheet, col_end, row_end, **kwargs):
        """
        Custom data loading and cleaning process for Database Danish Energy Agency.
        Uses col_end and row_end to load a specific portion of the Excel sheet.
        """
        return load_trim_based_sheet(self.file_path, sheet, col_end, row_end)
    
    def get_variable(self, variable_name):
        """
        Retrieves variables from the Database Danish Energy Agency for the given year and est.
        """
        variable_map = {
            "capex_investment": "Nominal investment (*total) [MEUR/MW_e]",
            "generating_capacity": "Generating capacity for one unit [MW_e]",
            "fixed_o_m": "Fixed O&M (*total) [EUR/MW_e/y]",
            "variable_o_m": "Variable O&M [EUR/MWh]",
            "lifetime_loads": "Average annual full-load hours [MWh_e/MW_e]",
            "lifetime_years": "Technical lifetime [years]",
            "construction_years": "Construction time [years]",
            "load_degradation": "Average annual degradation of full-load hours []"
        }
        
        # Look for the variable in the dataframe based on year and est
        try:
            value = self.data.loc[(self.data["Variable"] == variable_map[variable_name]) 
                                  & (self.data["Year"] == self.year) 
                                  & (self.data["est"] == self.est)]["Value"].values[0]
        except (IndexError, KeyError):
            # Set a default value for variable O&M if not found, or handle other exceptions
            if variable_name == "variable_o_m":
                value = 0  # Default value for variable_o_m
            else:
                raise ValueError(f"Variable '{variable_name}' not found for year {self.year} and est {self.est}.")
        
        return value
    
    def calculate_lcoe(self, 
                       capex_investment=None, 
                       generating_capacity=None,
                       fixed_o_m=None, 
                       variable_o_m=None, 
                       lifetime_loads=None, 
                       lifetime_years=None, 
                       construction_years=None, 
                       load_degradation=None):
        """
        Calculate LCOE using either user-provided or DataFrame-based default values.
        """
        # If any parameters are not provided, fetch them using the get_variable method
        if capex_investment is None:
            capex_investment = self.get_variable('capex_investment')
        
        if generating_capacity is None:
            generating_capacity = self.get_variable('generating_capacity')
        
        if fixed_o_m is None:
            fixed_o_m = self.get_variable('fixed_o_m')
        
        if variable_o_m is None:
            variable_o_m = self.get_variable('variable_o_m')
        
        if lifetime_loads is None:
            lifetime_loads = self.get_variable('lifetime_loads')
        
        if lifetime_years is None:
            lifetime_years = self.get_variable('lifetime_years')
        
        if construction_years is None:
            construction_years = self.get_variable('construction_years')
        
        if load_degradation is None:
            load_degradation = self.get_variable('load_degradation')

        # Energy and cost calculations
        annual_energy_output = lifetime_loads * generating_capacity
        total_capex = capex_investment * generating_capacity * 1_000_000  # Convert MEUR to EUR
        annual_opex = fixed_o_m * generating_capacity + variable_o_m * annual_energy_output
        
        # LCOE calculation
        LCOE = (
            (total_capex 
                + sum_discounted_years(annual_opex, lifetime_years, construction_years, self.discount_rate))
            / sum_discounted_years(annual_energy_output, lifetime_years, construction_years, self.discount_rate + load_degradation)
        )

        return LCOE  # EUR/MWh

class DatabaseGNESTE(LCOECalculator):
    def __init__(self, file_path, country, category, year, start_col = "2014", end_col = "2050", id_vars = ["Country", "Code", "Unit", "Category", "Notes"], discount_rate = 0.06,  **kwargs):
        """
        Accepts additional parameters (start_col, end_col) in the constructor.
        """

        self.year = year
        self.country = country
        self.category = category
        self.discount_rate = discount_rate
        
        # Call the base class constructor with file_path
        super().__init__(file_path, **kwargs)

        # Load the data using subclass-specific parameters
        self.data = self.load_data(start_col, end_col, id_vars)    
        
    def load_data(self, start_col, end_col, id_vars, **kwargs):
        """
        Custom data loading and cleaning process for Database GNESTE.
        Uses col_end and row_end to load a specific portion of the Excel sheet.
        """
        df_long = pivot_wide_to_long(self.file_path, start_col, end_col, id_vars)
        return df_long
    
    def get_variable(self, variable_name):
        """
        Retrieves variables from the Database GNESTE for the given year, country and category.
        """
        variable_map = {
            "capex_investment": "CAPEX",
            "fixed_o_m": "OPEX_F",
            "variable_o_m": "OPEX_V",
            "lifetime_years": "LIFETIME",
            "construction_years": "BUILDTIME"
        }
        
        # Look for the variable in the dataframe based on year, country and category
        try:
            value = self.data.loc[(self.data["Code"] == variable_map[variable_name]) 
                                  & (self.data["Year"] == self.year)
                                  & (self.data["Country"] == self.country)
                                  & (self.data["Category"] == self.category)]["Value"].values[0]
        except (IndexError, KeyError):
            # Set a default value for variable O&M if not found, or handle other exceptions
            if variable_name == "variable_o_m":
                value = 0  # Default value for variable_o_m
            elif variable_name == "construction_years":
                value = 0 # Default value for construction_years
            else:
                raise ValueError(f"Variable '{variable_name}' not found for year {self.year} and est {self.est}.")
        
        return value
    
    def calculate_lcoe(self, 
                       capex_investment=None, 
                       capacity_factor=0.15,
                       fixed_o_m=None, 
                       variable_o_m=None, 
                       lifetime_years=None, 
                       construction_years=None, 
                       load_degradation=0):
        """
        Calculate LCOE using either user-provided or DataFrame-based default values.
        """
        # If any parameters are not provided, fetch them using the get_variable method
        if capex_investment is None:
            capex_investment = self.get_variable('capex_investment')
        
        capacity_factor = capacity_factor
        
        if fixed_o_m is None:
            fixed_o_m = self.get_variable('fixed_o_m')
        
        if variable_o_m is None:
            variable_o_m = self.get_variable('variable_o_m')
        
        if lifetime_years is None:
            lifetime_years = self.get_variable('lifetime_years')
        
        if construction_years is None:
            construction_years = self.get_variable('construction_years')
        
        load_degradation = load_degradation

        # Energy and cost calculations
        # in every component it depends on the generating capacity in kW, numerator and denominator cancel itself out
        annual_energy_output = 8.76 * capacity_factor # /kw /year
        total_capex = capex_investment # /kw
        annual_opex_f = fixed_o_m # /kw /year
        annual_opex_v = variable_o_m * annual_energy_output * 1000 # / mWh so multiply by 1000 to get kWh
        
        # LCOE calculation
        LCOE = (
            (total_capex 
                + sum_discounted_years(annual_opex_f, lifetime_years, construction_years, self.discount_rate)
                + sum_discounted_years(annual_opex_v, lifetime_years, construction_years, self.discount_rate))
            / sum_discounted_years(annual_energy_output, lifetime_years, construction_years, self.discount_rate + load_degradation)
        )

        return LCOE  # EUR/MWh
    
    
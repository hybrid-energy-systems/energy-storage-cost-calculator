import pandas as pd
from cleaner import *
from loader import *

def load_cleaned_energy_storage_sheet(path_to_excel, sheet, col_end, row_end):
    """
    Loads and cleans an energy storage sheet from the Excel file, then converts it to a long format DataFrame.

    Parameters:
    - path_to_excel (str): The file path to the Excel file.
    - sheet (str): The name of the sheet to be loaded from the Excel file.
    - col_end (int): The last column index to be included in the trimmed DataFrame.
    - row_end (int): The last row index to be included in the trimmed DataFrame.

    Returns:
    - pd.DataFrame: A long format DataFrame with the cleaned data.
    """
        
    df = pd.read_excel(path_to_excel, sheet_name = sheet)
    
    years = get_var_to_flatten(df, 3, col_end, 2) # Column C=3 to K=11 in row 2
    ests = get_var_to_flatten(df, 3, col_end, 3) # Column C=3 to K=11 in row 3
    vars_to_flatten = [years, ests]
    var_names = ["Year", "est"]
    
    df_trimmed = trim_vertically(df, 6, row_end) # trim all rows before end row
    df_trimmed = trim_horizontally(df_trimmed, 2, col_end) # trim all columns before column B=2 and after column K=11 -> df with column B=2 to K=11
    df_trimmed = df_trimmed.dropna(how = "all")
    df_trimmed = df_trimmed.fillna(0)
    long_df = wide_to_long(df_trimmed, vars_to_flatten, var_names)
    return long_df
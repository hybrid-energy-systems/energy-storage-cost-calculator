import pandas as pd

def get_var_to_flatten(df, col_start, col_end, row):
    """
    Extract variable values to be flattened from a specific row and column range in a DataFrame and return them as a list. Assumes the data in a wide format, with potentially several rows of wide variables e.g. year and est.

    Parameters:
    - df (pd.DataFrame): DataFrame to extract data from.
    - col_start (int): Starting column index, already accounted for 1-based indices. col_start = 3 will take values starting from Column C in Excel
    - col_end (int): Ending column index, already accounted for 1-based indices. col_end = 4 will take values up until Column D in Excel (including D)
    - row (int): Row index to extract, already accounted for 1-based indices. row = 3 will take row 3 in Excel

    Returns:
    - list: Values from the variable to be flattened.
    """
    
    # Adjusting 1-based indices to 0-based indices
    var_row = df.iloc[row-2, col_start-1:col_end] # row-2 since first row is taken as header
    var_list = var_row.tolist()
    return var_list


def trim_vertically(df, row_start, row_end):
    """
    Trims the DataFrame vertically up to the specified row.

    Parameters:
    - df (pd.DataFrame): The DataFrame to trim.
    - row_start (int): The starting row index, already accounted for 1-based indices. row = 3 will trim all rows before row 3
    - row_end (int): The ending row index, already accounted for 1-based indices. row = 4 will trim all rows past row 4

    Returns:
    - pd.DataFrame: A trimmed DataFrame including all rows up to row (inclusive).
    """
    
    # adjusting 1-based indices to 0-based indices
    df_trimmed = df.iloc[row_start-2:row_end-1]
    return df_trimmed


def trim_horizontally(df, col_start, col_end):
    """
    Trims the DataFrame horizontally from the specified starting to ending column.

    Parameters:
    - df (pd.DataFrame): The DataFrame to trim.
    - col_start (int): The starting column index, already accounted for 1-based indices. col_start = 3 will take columns starting from Column C in Excel
    - col_end (int): The ending column index, already accounted for 1-based indices. col_end = 4 will take columns up until Column D in Excel (including D).

    Returns:
    - pd.DataFrame: A trimmed DataFrame including all columns from col_start to col_end (inclusive).
    """
    
    # adjusting 1-based indices to 0-based indices
    df_trimmed = df.iloc[:, col_start-1:col_end]
    
    return df_trimmed


def wide_to_long(df, vars_to_flatten, var_names):
    """
    Converts a wide format DataFrame to a long format DataFrame using specified variables to flatten and their names.

    Parameters:
    - df (pd.DataFrame): The wide format DataFrame to be converted.
    - vars_to_flatten (list of lists): A list containing lists of values to be flattened (e.g., years, estimates, etc.).
    - var_names (list of str): A list of names corresponding to each list in vars_to_flatten.

    Returns:
    - pd.DataFrame: A DataFrame in long format.
    """
    
    variables = df.iloc[:, 0]
    values = df.iloc[:, 1:]

    variable_repeated = variables.repeat(len(values.columns)).reset_index(drop=True)
    values_flattened = values.values.flatten()

    data = {
        'Variable': variable_repeated,
        'Value': values_flattened
    }

    for var_list, var_name in zip(vars_to_flatten, var_names):
        data[var_name] = var_list * len(variables)

    return pd.DataFrame(data)
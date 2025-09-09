def calculate_lcod(lcoe_surplus, lcos, efficiency):
    """
    Calculate the Levelized Cost of Delivery (LCOD).
    
    Parameters:
    - lcoe_surplus: Levelized cost of surplus energy (float)
    - lcos: Levelized cost of storage (float)
    - efficiency: Round-trip efficiency of the storage system (float, as a fraction, e.g., 0.85 for 85%)
    
    Returns:
    - LCOD: Levelized Cost of Delivery (float)
    """
    if efficiency <= 0 or efficiency > 1:
        raise ValueError("Efficiency must be between 0 and 1.")
    
    # Calculate LCOD
    lcod = (1 / efficiency) * lcoe_surplus + lcos
    return lcod

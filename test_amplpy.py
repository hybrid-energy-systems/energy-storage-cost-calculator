from amplpy import AMPL
try:
    print("--- Starting Test ---")
    ampl = AMPL()
    print("Setting solver to Gurobi...")
    ampl.option["solver"] = "gurobi"
    print("Defining a simple model...")
    ampl.eval("var x >= 0; maximize z: x; s.t. c1: x <= 5;")
    print("Solving the model...")
    ampl.solve()
    print("\n--- :white_check_mark: SUCCESS! ---")
    # This command is more reliable for checking the solver's output.
    print(f"Solver Message: {ampl.get_value('solve_message')}")
    print(f"Objective Value: {ampl.get_objective('z').value()}")
except Exception as e:
    print("\n--- :x: ERROR! ---")
    print(f"An error occurred: {e}")







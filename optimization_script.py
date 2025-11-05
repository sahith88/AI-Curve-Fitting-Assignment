import pandas as pd
import numpy as np
from scipy.optimize import minimize, differential_evolution, minimize_scalar
import time

# --- 1. Load Data (Using Full Path) ---

# IMPORTANT: 
# 1. Put an 'r' before the path.
# 2. Replace 'C:\Users\sahit\Desktop\flam' with your actual path.
# 3. Make sure to add '\xy_data.csv' at the end.

file_path = r'C:\Desktop\flam\xy_data.csv' 

# Load the data
try:
    data = pd.read_csv(file_path)
    data_points = data[['x', 'y']].values
    print(f"Data loaded successfully from {file_path}")
    print(f"Total points: {len(data_points)}")
except FileNotFoundError:
    print(f"--- ERROR ---")
    print(f"File not found at: {file_path}")
    print("Please double-check the path you copied and try again.")
except Exception as e:
    print(f"An error occurred loading the file: {e}")

# --- 2. Define Constants and Functions ---

if 'data_points' in locals():
    # Bounds for theta (radians)
    THETA_MAX_RAD = 50 * (np.pi / 180) 
    BOUNDS = [
        (0, THETA_MAX_RAD), # theta (radians)
        (-0.05, 0.05),      # M
        (0, 100)            # X
    ]
    T_RANGE = (6, 60) 

    def curve(t, theta, M, X):
        """Calculates the (x, y) coordinates of the parametric curve."""
        term_t_mag = np.exp(M * np.abs(t))
        term_sin_03t = np.sin(0.3 * t)
        x = (t * np.cos(theta) - term_t_mag * term_sin_03t * np.sin(theta) + X)
        y = (42 + t * np.sin(theta) + term_t_mag * term_sin_03t * np.cos(theta))
        return x, y

    def min_L1_distance_to_point(x_i, y_i, theta, M, X):
        """Finds the minimum L1 distance for a single point."""
        def L1_distance(t):
            x_pred, y_pred = curve(t, theta, M, X)
            return np.abs(x_i - x_pred) + np.abs(y_i - y_pred)
        
        result = minimize_scalar(L1_distance, bounds=T_RANGE, method='bounded')
        return result.fun

    def total_error(params, data_points):
        """The main cost function to be minimized."""
        theta, M, X = params
        total_L1_error = 0.0
        for x_i, y_i in data_points:
            total_L1_error += min_L1_distance_to_point(x_i, y_i, theta, M, X)
        return total_L1_error

    # --- 3. Run the Optimization (Stable Mode) ---
    print("\nStarting stable optimization (workers=1)...")
    print("This will take 5-15 minutes for 1500 data points. Please be patient.")
    
    start_time = time.time()
    
    # Using 'workers=1' for stability, as 'workers=-1' was failing
    result = differential_evolution(
        func=total_error, 
        bounds=BOUNDS, 
        args=(data_points,),
        strategy='best1bin', 
        popsize=15,          
        maxiter=1000,        
        tol=0.001,           
        workers=1           # Stable single-core mode
    )
    
    end_time = time.time()
    print(f"\nOptimization finished in { (end_time - start_time) / 60 :.2f} minutes.")

    # --- 4. Display Results ---
    final_theta_rad, final_M, final_X = result.x
    final_theta_deg = final_theta_rad * (180 / np.pi)

    print("\n--- Optimization Complete ---")
    print(f"Final Minimum L1 Error: {result.fun:.4f}")
    print(f"Convergence Status: {result.message}")
    print("\n--- Estimated Variables ---")
    print(f"Theta (radians): {final_theta_rad:.4f}")
    print(f"Theta (degrees): {final_theta_deg:.4f} deg")
    print(f"M:               {final_M:.4f}")
    print(f"X:               {final_X:.4f}")
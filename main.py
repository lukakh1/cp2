"""
Main Execution Script for ODE Solver Comparison.

This script:
1. Defines the SIR epidemic model
2. Sets up parameters and initial conditions
3. Runs multiple implicit ODE solvers
4. Compares results against a reference solution
5. Generates comprehensive visualizations and analysis
"""

import numpy as np
from scipy.integrate import solve_ivp
import time
import sys

from implicit_euler import implicit_euler
from dirk_solver import dirk_solver
from utils import compute_errors
from analysis import generate_all_plots


def depth_profile(t):
    """
    Define dive depth as a function of time (in minutes).
    
    Dive profile:
    - 0-5 min: Descent from surface to 30m
    - 5-25 min: Bottom time at 30m
    - 25-35 min: Ascent from 30m to 5m (safety stop)
    - 35-38 min: Safety stop at 5m
    - 38-40 min: Final ascent to surface
    
    Parameters:
    -----------
    t : float
        Time in minutes
    
    Returns:
    --------
    depth : float
        Depth in meters
    """
    if t < 5:  # Descent phase
        return 30 * (t / 5)
    elif t < 25:  # Bottom time
        return 30.0
    elif t < 35:  # Ascent to safety stop
        return 30 - 25 * ((t - 25) / 10)
    elif t < 38:  # Safety stop
        return 5.0
    else:  # Final ascent to surface
        return max(0.0, 5 - 5 * ((t - 38) / 2))


def ambient_pressure(depth):
    """
    Calculate ambient nitrogen partial pressure at a given depth.
    
    Uses the standard pressure formula:
    - P_total = P_surface + depth/10 (in bar)
    - P_nitrogen = P_total × 0.79 (nitrogen fraction in air)
    
    Parameters:
    -----------
    depth : float
        Depth in meters
    
    Returns:
    --------
    P_N2 : float
        Nitrogen partial pressure in bar
    """
    P_surface = 1.0  # Atmospheric pressure at sea level (bar)
    P_total = P_surface + depth / 10.0  # Total pressure at depth
    return P_total * 0.79  # Nitrogen partial pressure (79% of air)


def decompression_model(t, y, half_times):
    """
    Scuba diver decompression model equations.
    
    Models nitrogen absorption and release in multiple tissue compartments
    during a dive. Based on the Bühlmann decompression algorithm.
    
    Each tissue compartment follows first-order kinetics:
        dP_i/dt = (P_ambient - P_i) / τ_i
    
    where:
    - P_i: Nitrogen partial pressure in tissue compartment i
    - P_ambient: Ambient nitrogen pressure at current depth
    - τ_i: Time constant for compartment i (related to half-time)
    
    Parameters:
    -----------
    t : float
        Time in minutes
    y : ndarray
        State vector [P_1, P_2, ..., P_n] where P_i is nitrogen pressure
        in tissue compartment i (in bar)
    half_times : list or ndarray
        Half-times for each tissue compartment (in minutes)
    
    Returns:
    --------
    dydt : ndarray
        Derivatives [dP_1/dt, dP_2/dt, ..., dP_n/dt]
    """
    # Get current depth and ambient nitrogen pressure
    depth = depth_profile(t)
    P_amb = ambient_pressure(depth)
    
    # Calculate derivatives for each tissue compartment
    n_compartments = len(y)
    dydt = np.zeros(n_compartments)
    
    for i in range(n_compartments):
        # Convert half-time to time constant: τ = t_half / ln(2)
        tau = half_times[i] / np.log(2)
        
        # First-order kinetics: rate proportional to pressure difference
        dydt[i] = (P_amb - y[i]) / tau
    
    return dydt


def main():
    """
    Main execution function.
    """
    print("="*70)
    print("NUMERICAL ODE SOLVER COMPARISON PROJECT")
    print("Scuba Diver Decompression Model")
    print("="*70)
    
    # ========================================================================
    # PARAMETERS AND INITIAL CONDITIONS
    # ========================================================================
    
    # Tissue compartment half-times (minutes)
    # Represents different tissue types from fast (blood) to slow (fat)
    half_times = np.array([5, 10, 20, 40, 80, 120])
    n_compartments = len(half_times)
    
    # Initial conditions: nitrogen pressure in each compartment at surface
    # At sea level, breathing air, nitrogen partial pressure is 0.79 bar
    P_surface_N2 = 0.79  # bar
    y0 = np.full(n_compartments, P_surface_N2)
    
    # Time span (minutes)
    t_span = (0, 60)  # 60-minute dive
    
    # Step sizes to test
    step_sizes = [0.5, 0.1]
    
    print("\nMODEL PARAMETERS:")
    print(f"  Number of tissue compartments: {n_compartments}")
    print(f"  Tissue half-times (min): {half_times.tolist()}")
    print(f"  Surface nitrogen pressure: {P_surface_N2} bar")
    print(f"\nDIVE PROFILE:")
    print(f"  0-5 min: Descent to 30m")
    print(f"  5-25 min: Bottom time at 30m")
    print(f"  25-35 min: Ascent to 5m (safety stop)")
    print(f"  35-38 min: Safety stop at 5m")
    print(f"  38-40 min: Final ascent to surface")
    print(f"\nINITIAL CONDITIONS:")
    print(f"  All compartments start at {P_surface_N2} bar (surface pressure)")
    print(f"\nTIME SPAN: {t_span[0]} to {t_span[1]} minutes")
    print(f"STEP SIZES: {step_sizes}")
    
    # Create ODE function with fixed parameters
    def f(t, y):
        return decompression_model(t, y, half_times)
    
    # ========================================================================
    # REFERENCE SOLUTION (scipy)
    # ========================================================================
    
    print("\n" + "="*70)
    print("COMPUTING REFERENCE SOLUTION (scipy.integrate.solve_ivp)")
    print("="*70)
    
    start_time = time.time()
    sol_ref = solve_ivp(f, t_span, y0, method='Radau', dense_output=True, 
                       rtol=1e-10, atol=1e-12)
    ref_time = time.time() - start_time
    
    print(f"Reference solution computed in {ref_time:.6f} seconds")
    print(f"Number of function evaluations: {sol_ref.nfev}")
    
    # ========================================================================
    # RUN SOLVERS FOR EACH STEP SIZE
    # ========================================================================
    
    for h in step_sizes:
        print("\n" + "="*70)
        print(f"RUNNING SOLVERS WITH STEP SIZE h = {h}")
        print("="*70)
        
        results_dict = {}
        stats_dict = {}
        execution_times = {}
        error_dict = {}
        
        # ====================================================================
        # IMPLICIT EULER (Newton)
        # ====================================================================
        
        print("\n[1/2] Running Implicit Euler (Newton's method)...")
        start_time = time.time()
        t_euler, y_euler, stats_euler = implicit_euler(f, y0, t_span, h, 
                                                       newton_tol=1e-6, 
                                                       max_iter=50,
                                                       use_fixed_point=False)
        euler_time = time.time() - start_time
        
        print(f"  ✓ Completed in {euler_time:.6f} seconds")
        print(f"  ✓ {len(t_euler)} time steps")
        
        conv_stats = stats_euler['tracker'].get_statistics()
        print(f"  ✓ Average Newton iterations: {conv_stats['avg_iterations']:.2f}")
        print(f"  ✓ Failed steps: {conv_stats['failed_steps']}")
        
        # Interpolate reference solution at Euler time points
        y_ref_euler = sol_ref.sol(t_euler).T
        errors_euler = compute_errors(y_euler, y_ref_euler)
        
        print(f"  ✓ Mean L2 error: {errors_euler['mean_l2']:.6e}")
        print(f"  ✓ Final L2 error: {errors_euler['final_l2']:.6e}")
        
        method_name = f"Implicit Euler (h={h})"
        results_dict[method_name] = (t_euler, y_euler)
        stats_dict[method_name] = stats_euler
        execution_times[method_name] = euler_time
        error_dict[method_name] = (t_euler, errors_euler)
        
        # ====================================================================
        # DIRK (SDIRK2)
        # ====================================================================
        
        print("\n[2/2] Running DIRK (SDIRK2 method)...")
        start_time = time.time()
        t_dirk, y_dirk, stats_dirk = dirk_solver(f, y0, t_span, h, 
                                                newton_tol=1e-6, 
                                                max_iter=50)
        dirk_time = time.time() - start_time
        
        print(f"  ✓ Completed in {dirk_time:.6f} seconds")
        print(f"  ✓ {len(t_dirk)} time steps")
        
        conv_stats = stats_dirk['tracker'].get_statistics()
        print(f"  ✓ Average Newton iterations: {conv_stats['avg_iterations']:.2f}")
        print(f"  ✓ Failed steps: {conv_stats['failed_steps']}")
        
        # Interpolate reference solution at DIRK time points
        y_ref_dirk = sol_ref.sol(t_dirk).T
        errors_dirk = compute_errors(y_dirk, y_ref_dirk)
        
        print(f"  ✓ Mean L2 error: {errors_dirk['mean_l2']:.6e}")
        print(f"  ✓ Final L2 error: {errors_dirk['final_l2']:.6e}")
        
        method_name = f"DIRK (h={h})"
        results_dict[method_name] = (t_dirk, y_dirk)
        stats_dict[method_name] = stats_dirk
        execution_times[method_name] = dirk_time
        error_dict[method_name] = (t_dirk, errors_dirk)
        
        # ====================================================================
        # GENERATE OUTPUTS
        # ====================================================================
        
        output_dir = f'results/h_{h}'
        generate_all_plots(results_dict, error_dict, stats_dict, 
                          execution_times, output_dir)
    
    # ========================================================================
    # PHYSICAL VALIDITY CHECKS
    # ========================================================================
    
    print("\n" + "="*70)
    print("PHYSICAL VALIDITY CHECKS")
    print("="*70)
    
    for method_name, (t, y) in results_dict.items():
        print(f"\n{method_name}:")
        
        # Check 1: No negative pressures
        min_pressure = np.min(y)
        print(f"  Min nitrogen pressure: {min_pressure:.4f} bar (should be >= 0)")
        
        # Check 2: Pressures don't exceed reasonable bounds
        max_pressure = np.max(y)
        max_ambient = ambient_pressure(30)  # Max depth is 30m
        print(f"  Max nitrogen pressure: {max_pressure:.4f} bar")
        print(f"  Max ambient pressure: {max_ambient:.4f} bar (at 30m depth)")
        
        # Check 3: Fast tissues respond faster than slow tissues
        # At bottom time (around t=15 min), fast tissue should have higher pressure
        idx_bottom = np.argmin(np.abs(t - 15))  # Find index closest to t=15
        fast_tissue = y[idx_bottom, 0]  # Compartment 1 (5 min half-time)
        slow_tissue = y[idx_bottom, -1]  # Compartment 6 (120 min half-time)
        print(f"  At t=15min (bottom): Fast tissue={fast_tissue:.4f}, Slow tissue={slow_tissue:.4f}")
        print(f"  Fast tissue loading faster: {fast_tissue > slow_tissue}")
    
    print("\n" + "="*70)
    print("SIMULATION COMPLETED SUCCESSFULLY")
    print("="*70)
    print("\nCheck the 'results/' directory for:")
    print("  - Time series plots")
    print("  - Phase portraits")
    print("  - Error analysis")
    print("  - Convergence plots")
    print("  - Comparison tables")
    print("  - CSV data files")


if __name__ == "__main__":
    main()

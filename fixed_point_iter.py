"""
Fixed Point Iteration Solver.

This module implements fixed point iteration for solving equations of the form:
    x = g(x)

The iteration scheme is:
    x_{k+1} = g(x_k)

Convergence is guaranteed if |g'(x)| < 1 in a neighborhood of the fixed point.
"""

import numpy as np


def fixed_point_solve(g, x0, tol=1e-6, max_iter=100, verbose=False):
    """
    Solve x = g(x) using fixed point iteration.
    
    The iteration continues until either:
    - ||x_{k+1} - x_k|| < tol (convergence)
    - Number of iterations exceeds max_iter (failure)
    
    Parameters:
    -----------
    g : callable
        Function g(x) such that we want to solve x = g(x)
        Should accept and return numpy arrays
    x0 : ndarray
        Initial guess for the solution
    tol : float, optional
        Convergence tolerance (default: 1e-6)
    max_iter : int, optional
        Maximum number of iterations (default: 100)
    verbose : bool, optional
        If True, print iteration information (default: False)
    
    Returns:
    --------
    x : ndarray
        Approximate solution
    converged : bool
        True if iteration converged, False otherwise
    n_iter : int
        Number of iterations performed
    
    Examples:
    ---------
    >>> # Solve x = cos(x)
    >>> g = lambda x: np.cos(x)
    >>> x, converged, n_iter = fixed_point_solve(g, np.array([0.5]))
    >>> print(f"Solution: {x[0]:.6f}, Converged: {converged}, Iterations: {n_iter}")
    """
    x = x0.copy()
    
    for k in range(max_iter):
        x_new = g(x)
        
        # Compute the change
        delta = np.linalg.norm(x_new - x)
        
        if verbose:
            print(f"Iteration {k+1}: ||x_new - x|| = {delta:.2e}")
        
        # Check convergence
        if delta < tol:
            if verbose:
                print(f"Converged in {k+1} iterations")
            return x_new, True, k + 1
        
        x = x_new
    
    # Did not converge
    if verbose:
        print(f"Failed to converge in {max_iter} iterations")
    
    return x, False, max_iter


def fixed_point_solve_with_relaxation(g, x0, omega=0.5, tol=1e-6, max_iter=100, verbose=False):
    """
    Solve x = g(x) using fixed point iteration with relaxation.
    
    The relaxation scheme is:
        x_{k+1} = (1-ω)x_k + ω*g(x_k)
    
    where ω ∈ (0, 1] is the relaxation parameter.
    - ω = 1: standard fixed point iteration
    - ω < 1: under-relaxation (can improve convergence for some problems)
    
    Parameters:
    -----------
    g : callable
        Function g(x) such that we want to solve x = g(x)
    x0 : ndarray
        Initial guess for the solution
    omega : float, optional
        Relaxation parameter (default: 0.5)
    tol : float, optional
        Convergence tolerance (default: 1e-6)
    max_iter : int, optional
        Maximum number of iterations (default: 100)
    verbose : bool, optional
        If True, print iteration information (default: False)
    
    Returns:
    --------
    x : ndarray
        Approximate solution
    converged : bool
        True if iteration converged, False otherwise
    n_iter : int
        Number of iterations performed
    """
    x = x0.copy()
    
    for k in range(max_iter):
        g_x = g(x)
        x_new = (1 - omega) * x + omega * g_x
        
        # Compute the change
        delta = np.linalg.norm(x_new - x)
        
        if verbose:
            print(f"Iteration {k+1}: ||x_new - x|| = {delta:.2e}")
        
        # Check convergence
        if delta < tol:
            if verbose:
                print(f"Converged in {k+1} iterations")
            return x_new, True, k + 1
        
        x = x_new
    
    # Did not converge
    if verbose:
        print(f"Failed to converge in {max_iter} iterations")
    
    return x, False, max_iter

"""
Utility functions for numerical ODE solvers.

This module provides helper functions for:
- Jacobian computation (numerical approximation)
- Error metrics (L2 norm, max error)
- Timing utilities
- Convergence tracking
"""

import numpy as np
import time
from functools import wraps


def compute_jacobian(f, t, y, h=1e-7):
    """
    Compute the Jacobian matrix of f with respect to y using finite differences.
    
    For a function f: R^n -> R^n, the Jacobian J is an n×n matrix where
    J[i,j] = ∂f_i/∂y_j
    
    Parameters:
    -----------
    f : callable
        Function f(t, y) that returns dy/dt
    t : float
        Current time
    y : ndarray
        Current state vector (shape: (n,))
    h : float, optional
        Step size for finite difference approximation (default: 1e-7)
    
    Returns:
    --------
    J : ndarray
        Jacobian matrix (shape: (n, n))
    """
    n = len(y)
    J = np.zeros((n, n))
    f0 = f(t, y)
    
    for j in range(n):
        y_perturbed = y.copy()
        y_perturbed[j] += h
        f_perturbed = f(t, y_perturbed)
        J[:, j] = (f_perturbed - f0) / h
    
    return J


def l2_norm(y1, y2):
    """
    Compute the L2 (Euclidean) norm of the difference between two vectors.
    
    L2 norm = sqrt(sum((y1 - y2)^2))
    
    Parameters:
    -----------
    y1, y2 : ndarray
        Vectors to compare
    
    Returns:
    --------
    float
        L2 norm of the difference
    """
    return np.linalg.norm(y1 - y2)


def max_error(y1, y2):
    """
    Compute the maximum absolute error between two vectors.
    
    Max error = max(|y1 - y2|)
    
    Parameters:
    -----------
    y1, y2 : ndarray
        Vectors to compare
    
    Returns:
    --------
    float
        Maximum absolute error
    """
    return np.max(np.abs(y1 - y2))


def compute_errors(y_computed, y_reference):
    """
    Compute both L2 norm and max error between computed and reference solutions.
    
    Parameters:
    -----------
    y_computed : ndarray
        Computed solution (shape: (n_steps, n_vars))
    y_reference : ndarray
        Reference solution (shape: (n_steps, n_vars))
    
    Returns:
    --------
    dict
        Dictionary containing 'l2_error' and 'max_error'
    """
    l2_errors = np.array([l2_norm(y_computed[i], y_reference[i]) 
                          for i in range(len(y_computed))])
    max_errors = np.array([max_error(y_computed[i], y_reference[i]) 
                           for i in range(len(y_computed))])
    
    return {
        'l2_error': l2_errors,
        'max_error': max_errors,
        'mean_l2': np.mean(l2_errors),
        'mean_max': np.mean(max_errors),
        'final_l2': l2_errors[-1],
        'final_max': max_errors[-1]
    }


def timer(func):
    """
    Decorator to measure execution time of a function.
    
    Usage:
    ------
    @timer
    def my_function():
        # function code
    
    Returns:
    --------
    The decorated function returns (result, elapsed_time)
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        elapsed_time = time.time() - start_time
        return result, elapsed_time
    return wrapper


class ConvergenceTracker:
    """
    Track convergence statistics for iterative solvers.
    
    Attributes:
    -----------
    iterations : list
        Number of iterations at each step
    convergence_flags : list
        Boolean flags indicating successful convergence
    """
    
    def __init__(self):
        self.iterations = []
        self.convergence_flags = []
    
    def add_step(self, n_iter, converged):
        """
        Record convergence information for a single step.
        
        Parameters:
        -----------
        n_iter : int
            Number of iterations used
        converged : bool
            Whether the iteration converged
        """
        self.iterations.append(n_iter)
        self.convergence_flags.append(converged)
    
    def get_statistics(self):
        """
        Compute summary statistics of convergence behavior.
        
        Returns:
        --------
        dict
            Dictionary with convergence statistics
        """
        return {
            'total_steps': len(self.iterations),
            'avg_iterations': np.mean(self.iterations) if self.iterations else 0,
            'max_iterations': np.max(self.iterations) if self.iterations else 0,
            'min_iterations': np.min(self.iterations) if self.iterations else 0,
            'convergence_rate': np.mean(self.convergence_flags) if self.convergence_flags else 0,
            'failed_steps': np.sum(~np.array(self.convergence_flags))
        }
    
    def get_iterations_array(self):
        """
        Get iterations as numpy array.
        
        Returns:
        --------
        ndarray
            Array of iteration counts
        """
        return np.array(self.iterations)

"""
Implicit Euler Method for solving ODEs.

The Implicit Euler method is a first-order implicit numerical method for solving
initial value problems of the form:
    dy/dt = f(t, y)
    y(t0) = y0

The method uses the backward difference formula:
    y_{n+1} = y_n + h * f(t_{n+1}, y_{n+1})

This is an implicit equation that must be solved for y_{n+1} at each step.
We use Newton's method to solve this nonlinear system.
"""

import numpy as np
import warnings
from utils import compute_jacobian, ConvergenceTracker


def implicit_euler(f, y0, t_span, h, newton_tol=1e-6, max_iter=50, use_fixed_point=False):
    """
    Solve an ODE using the Implicit Euler method.
    
    The implicit equation y_{n+1} = y_n + h*f(t_{n+1}, y_{n+1}) is solved
    using Newton's method at each time step.
    
    Newton's method for solving F(y_{n+1}) = 0 where:
        F(y) = y - y_n - h*f(t_{n+1}, y)
    
    The iteration is:
        y^{(k+1)} = y^{(k)} - [J_F(y^{(k)})]^{-1} * F(y^{(k)})
    
    where J_F is the Jacobian of F:
        J_F = I - h*J_f
    
    Parameters:
    -----------
    f : callable
        Function f(t, y) that computes dy/dt
    y0 : ndarray
        Initial condition (shape: (n,))
    t_span : tuple
        Time interval (t_start, t_end)
    h : float
        Time step size
    newton_tol : float, optional
        Tolerance for Newton iteration (default: 1e-6)
    max_iter : int, optional
        Maximum Newton iterations per step (default: 50)
    use_fixed_point : bool, optional
        If True, use fixed point iteration instead of Newton (default: False)
    
    Returns:
    --------
    t : ndarray
        Time points (shape: (n_steps,))
    y : ndarray
        Solution at each time point (shape: (n_steps, n))
    stats : dict
        Statistics including convergence tracker and method info
    """
    t_start, t_end = t_span
    n_steps = int(np.ceil((t_end - t_start) / h)) + 1
    t = np.linspace(t_start, t_end, n_steps)
    h_actual = t[1] - t[0]  # Actual step size after discretization
    
    n = len(y0)
    y = np.zeros((n_steps, n))
    y[0] = y0
    
    tracker = ConvergenceTracker()
    
    for i in range(n_steps - 1):
        t_next = t[i + 1]
        y_current = y[i]
        
        if use_fixed_point:
            # Fixed point iteration: y = y_n + h*f(t_{n+1}, y)
            y_next, converged, n_iter = _fixed_point_step(
                f, t_next, y_current, h_actual, newton_tol, max_iter
            )
        else:
            # Newton's method
            y_next, converged, n_iter = _newton_step(
                f, t_next, y_current, h_actual, newton_tol, max_iter
            )
        
        y[i + 1] = y_next
        tracker.add_step(n_iter, converged)
        
        if not converged:
            warnings.warn(
                f"Newton iteration did not converge at t={t_next:.4f} "
                f"(step {i+1}/{n_steps-1}). Continuing with current estimate.",
                RuntimeWarning
            )
    
    stats = {
        'tracker': tracker,
        'method': 'Implicit Euler (Fixed Point)' if use_fixed_point else 'Implicit Euler (Newton)',
        'step_size': h_actual,
        'n_steps': n_steps
    }
    
    return t, y, stats


def _newton_step(f, t_next, y_current, h, tol, max_iter):
    """
    Perform one step of Implicit Euler using Newton's method.
    
    Solves: F(y) = y - y_current - h*f(t_next, y) = 0
    
    Parameters:
    -----------
    f : callable
        ODE function f(t, y)
    t_next : float
        Next time point
    y_current : ndarray
        Current solution value
    h : float
        Step size
    tol : float
        Convergence tolerance
    max_iter : int
        Maximum iterations
    
    Returns:
    --------
    y_next : ndarray
        Solution at next time step
    converged : bool
        Whether Newton iteration converged
    n_iter : int
        Number of iterations performed
    """
    n = len(y_current)
    y = y_current.copy()  # Initial guess
    
    for k in range(max_iter):
        # Compute F(y) = y - y_current - h*f(t_next, y)
        F = y - y_current - h * f(t_next, y)
        
        # Check convergence
        if np.linalg.norm(F) < tol:
            return y, True, k + 1
        
        # Compute Jacobian: J_F = I - h*J_f
        J_f = compute_jacobian(f, t_next, y)
        J_F = np.eye(n) - h * J_f
        
        # Newton update: y_new = y - J_F^{-1} * F
        try:
            delta = np.linalg.solve(J_F, F)
            y = y - delta
        except np.linalg.LinAlgError:
            # Singular matrix, return current estimate
            return y, False, k + 1
    
    return y, False, max_iter


def _fixed_point_step(f, t_next, y_current, h, tol, max_iter):
    """
    Perform one step of Implicit Euler using fixed point iteration.
    
    Iteration: y^{(k+1)} = y_current + h*f(t_next, y^{(k)})
    
    Parameters:
    -----------
    f : callable
        ODE function f(t, y)
    t_next : float
        Next time point
    y_current : ndarray
        Current solution value
    h : float
        Step size
    tol : float
        Convergence tolerance
    max_iter : int
        Maximum iterations
    
    Returns:
    --------
    y_next : ndarray
        Solution at next time step
    converged : bool
        Whether iteration converged
    n_iter : int
        Number of iterations performed
    """
    y = y_current.copy()  # Initial guess
    
    for k in range(max_iter):
        y_new = y_current + h * f(t_next, y)
        
        # Check convergence
        if np.linalg.norm(y_new - y) < tol:
            return y_new, True, k + 1
        
        y = y_new
    
    return y, False, max_iter

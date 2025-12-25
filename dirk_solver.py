"""
Diagonally Implicit Runge-Kutta (DIRK) Method for solving ODEs.

This module implements a 2-stage SDIRK (Singly Diagonally Implicit Runge-Kutta)
method for solving initial value problems of the form:
    dy/dt = f(t, y)
    y(t0) = y0

SDIRK methods have the form:
    Y_i = y_n + h * Σ_{j=1}^{i} a_{ij} * f(t_n + c_j*h, Y_j)
    y_{n+1} = y_n + h * Σ_{i=1}^{s} b_i * f(t_n + c_i*h, Y_i)

For SDIRK methods, a_{ij} = 0 for j > i and a_{ii} = γ for all i (diagonal).
This means each stage equation is implicit but can be solved independently.

We use the 2-stage SDIRK2 method (L-stable, order 2):
    γ = (2 - √2) / 2 ≈ 0.2929
    
    Butcher tableau:
        γ   | γ    0
        1-γ | 1-2γ γ
        ----+--------
            | 1/2  1/2
"""

import numpy as np
import warnings
from utils import compute_jacobian, ConvergenceTracker


# SDIRK2 coefficients
GAMMA = (2 - np.sqrt(2)) / 2  # ≈ 0.2929


def dirk_solver(f, y0, t_span, h, newton_tol=1e-6, max_iter=50):
    """
    Solve an ODE using the 2-stage SDIRK2 method.
    
    The method is L-stable and has order 2 accuracy.
    
    At each time step, we solve two stage equations:
        Stage 1: Y_1 = y_n + h*γ*f(t_n + γ*h, Y_1)
        Stage 2: Y_2 = y_n + h*(1-2γ)*f(t_n + γ*h, Y_1) + h*γ*f(t_n + (1-γ)*h, Y_2)
    
    Then update:
        y_{n+1} = y_n + h/2 * [f(t_n + γ*h, Y_1) + f(t_n + (1-γ)*h, Y_2)]
    
    Each stage equation is solved using Newton's method.
    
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
        Maximum Newton iterations per stage (default: 50)
    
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
    
    # SDIRK2 coefficients
    gamma = GAMMA
    c1 = gamma
    c2 = 1 - gamma
    a11 = gamma
    a21 = 1 - 2*gamma
    a22 = gamma
    b1 = 0.5
    b2 = 0.5
    
    for i in range(n_steps - 1):
        t_current = t[i]
        y_current = y[i]
        
        # Stage 1: Y_1 = y_n + h*γ*f(t_n + γ*h, Y_1)
        t1 = t_current + c1 * h_actual
        Y1, converged1, n_iter1 = _solve_stage(
            f, t1, y_current, np.zeros(n), h_actual * a11, newton_tol, max_iter
        )
        
        if not converged1:
            warnings.warn(
                f"Stage 1 Newton iteration did not converge at t={t_current:.4f}",
                RuntimeWarning
            )
        
        # Stage 2: Y_2 = y_n + h*(1-2γ)*f(t_n + γ*h, Y_1) + h*γ*f(t_n + (1-γ)*h, Y_2)
        t2 = t_current + c2 * h_actual
        k1 = f(t1, Y1)
        rhs_offset = h_actual * a21 * k1
        Y2, converged2, n_iter2 = _solve_stage(
            f, t2, y_current, rhs_offset, h_actual * a22, newton_tol, max_iter
        )
        
        if not converged2:
            warnings.warn(
                f"Stage 2 Newton iteration did not converge at t={t_current:.4f}",
                RuntimeWarning
            )
        
        # Update: y_{n+1} = y_n + h * (b1*k1 + b2*k2)
        k2 = f(t2, Y2)
        y[i + 1] = y_current + h_actual * (b1 * k1 + b2 * k2)
        
        # Track convergence (average of both stages)
        total_iter = n_iter1 + n_iter2
        both_converged = converged1 and converged2
        tracker.add_step(total_iter, both_converged)
    
    stats = {
        'tracker': tracker,
        'method': 'DIRK (SDIRK2)',
        'step_size': h_actual,
        'n_steps': n_steps,
        'gamma': gamma
    }
    
    return t, y, stats


def _solve_stage(f, t_stage, y_current, rhs_offset, h_coeff, tol, max_iter):
    """
    Solve a single DIRK stage equation using Newton's method.
    
    Solves: Y = y_current + rhs_offset + h_coeff * f(t_stage, Y)
    
    This is equivalent to solving:
        F(Y) = Y - y_current - rhs_offset - h_coeff * f(t_stage, Y) = 0
    
    Parameters:
    -----------
    f : callable
        ODE function f(t, y)
    t_stage : float
        Time for this stage
    y_current : ndarray
        Current solution value
    rhs_offset : ndarray
        Additional offset from previous stages
    h_coeff : float
        Coefficient multiplying f (e.g., h*γ)
    tol : float
        Convergence tolerance
    max_iter : int
        Maximum iterations
    
    Returns:
    --------
    Y : ndarray
        Stage value
    converged : bool
        Whether Newton iteration converged
    n_iter : int
        Number of iterations performed
    """
    n = len(y_current)
    Y = y_current.copy()  # Initial guess
    
    for k in range(max_iter):
        # Compute F(Y) = Y - y_current - rhs_offset - h_coeff*f(t_stage, Y)
        F = Y - y_current - rhs_offset - h_coeff * f(t_stage, Y)
        
        # Check convergence
        if np.linalg.norm(F) < tol:
            return Y, True, k + 1
        
        # Compute Jacobian: J_F = I - h_coeff*J_f
        J_f = compute_jacobian(f, t_stage, Y)
        J_F = np.eye(n) - h_coeff * J_f
        
        # Newton update: Y_new = Y - J_F^{-1} * F
        try:
            delta = np.linalg.solve(J_F, F)
            Y = Y - delta
        except np.linalg.LinAlgError:
            # Singular matrix, return current estimate
            return Y, False, k + 1
    
    return Y, False, max_iter

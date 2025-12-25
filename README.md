# Numerical ODE Solver Comparison Project (cp2)

A comprehensive Python implementation comparing implicit numerical methods for solving ordinary differential equations (ODEs), applied to the **Scuba Diver Decompression Model**.

## Overview

This project implements and compares two implicit ODE solvers:
1. **Implicit Euler Method** - First-order implicit method with Newton iteration
2. **DIRK (SDIRK2) Method** - Second-order diagonally implicit Runge-Kutta method

Both methods are applied to a **Scuba Diver Decompression Model**, which simulates nitrogen absorption and release in multiple tissue compartments during a dive.

## Mathematical Background

### Scuba Decompression Model

The model tracks nitrogen absorption and release in body tissues during a dive. Based on the Bühlmann decompression algorithm, it uses multiple tissue compartments with different half-times.

**ODE for each tissue compartment i**:
```
dP_i/dt = (P_ambient - P_i) / τ_i
```

Where:
- **P_i(t)**: Nitrogen partial pressure in tissue compartment i (bar)
- **P_ambient(t)**: Ambient nitrogen pressure at current depth (bar)
- **τ_i**: Time constant for compartment i (τ = t_half / ln(2))

**Ambient pressure calculation**:
```
P_total(depth) = P_surface + depth/10  (bar)
P_nitrogen = P_total × 0.79  (nitrogen fraction in air)
```

**Dive Profile** (60-minute recreational dive):
- **0-5 min**: Descent to 30m
- **5-25 min**: Bottom time at 30m
- **25-35 min**: Ascent to 5m (safety stop)
- **35-38 min**: Safety stop at 5m
- **38-40 min**: Final ascent to surface

### Numerical Methods

#### Implicit Euler Method

The Implicit Euler method uses the backward difference formula:

```
y_{n+1} = y_n + h * f(t_{n+1}, y_{n+1})
```

This implicit equation is solved using **Newton's method** at each time step.

**Advantages:**
- Unconditionally stable (A-stable)
- Simple to implement
- Good for stiff problems

**Disadvantages:**
- Only first-order accurate
- Requires solving nonlinear system at each step

#### DIRK (SDIRK2) Method

A 2-stage Singly Diagonally Implicit Runge-Kutta method with:
- **Order**: 2 (second-order accurate)
- **Stability**: L-stable
- **Stages**: 2

**Advantages:**
- Higher accuracy than Implicit Euler
- L-stable (excellent for stiff problems)
- Diagonal structure simplifies implementation

**Disadvantages:**
- More computationally expensive per step
- Requires solving two stage equations per step

## Project Structure

```
cp2/
├── main.py                  # Main execution script
├── implicit_euler.py        # Implicit Euler solver implementation
├── dirk_solver.py          # DIRK method implementation
├── fixed_point_iter.py     # Fixed point iteration solver
├── utils.py                # Helper functions (Jacobian, errors, timing)
├── analysis.py             # Visualization and comparison tools
├── results/                # Output directory
│   ├── h_0.5/             # Results for step size h=0.5
│   │   ├── plots/         # Generated plots
│   │   └── data/          # CSV files and tables
│   └── h_0.1/             # Results for step size h=0.1
│       ├── plots/
│       └── data/
└── README.md              # This file
```

## Installation

### Requirements

- Python 3.7+
- NumPy
- SciPy
- Matplotlib
- Pandas

### Install Dependencies

```bash
pip install numpy scipy matplotlib pandas
```

Or using conda:

```bash
conda install numpy scipy matplotlib pandas
```

## Usage

### Basic Usage

Run the main script:

```bash
cd cp2
python main.py
```

This will:
1. Solve the SIR model using both methods with step sizes h=0.5 and h=0.1
2. Compare against a high-accuracy reference solution (scipy's Radau method)
3. Generate comprehensive visualizations and analysis
4. Save all results to the `results/` directory

### Expected Output

**Console Output:**
- Model parameters and initial conditions
- Execution times for each method
- Average Newton iterations per step
- Error metrics (L2 norm, max error)
- Comparison table
- Conservation check (S+I+R should equal N)

**Generated Files:**

For each step size (h=0.5 and h=0.1):

1. **Plots** (`results/h_X.X/plots/`):
   - `time_series.png` - S(t), I(t), R(t) over time
   - `phase_portrait.png` - S vs I phase space
   - `errors.png` - Error evolution vs reference solution
   - `convergence.png` - Newton iterations per step

2. **Data** (`results/h_X.X/data/`):
   - `results.csv` - Complete solution data
   - `comparison_table.csv` - Method comparison metrics

## Example Results

### Typical Output

```
COMPARISON TABLE
================================================================================
Method                  Step Size  Execution Time (s)  Avg Iterations  ...
Implicit Euler (h=0.5)  0.5000     0.123456           3.45            ...
DIRK (h=0.5)           0.5000     0.234567           6.78            ...
```

### Key Observations

1. **Accuracy**: DIRK method typically achieves lower errors due to second-order accuracy
2. **Computational Cost**: DIRK requires more iterations (2 stages per step)
3. **Stability**: Both methods are stable for the SIR model
4. **Conservation**: Both methods preserve S+I+R = N to machine precision

## Customization

### Modify Parameters

Edit `main.py` to change:

```python
# Tissue compartment half-times (minutes)
half_times = np.array([5, 10, 20, 40, 80, 120])

# Initial nitrogen pressure (bar, at surface)
P_surface_N2 = 0.79

# Time span (minutes)
t_span = (0, 60)

# Step sizes
step_sizes = [0.5, 0.1]
```

### Modify Dive Profile

Edit the `depth_profile(t)` function in `main.py` to change the dive:

```python
def depth_profile(t):
    # Example: deeper dive to 40m
    if t < 5:
        return 40 * (t / 5)  # Descend to 40m
    elif t < 30:
        return 40.0  # Bottom time
    # ... etc
```

### Use Different ODE System

The decompression model can be adapted to other diving scenarios:
- Different gas mixtures (Nitrox, Trimix)
- Multi-level dives
- Repetitive dives

Or replace with a completely different ODE system by modifying the model function.

### Adjust Solver Tolerances

Modify Newton iteration parameters:

```python
t, y, stats = implicit_euler(f, y0, t_span, h, 
                            newton_tol=1e-8,    # Tighter tolerance
                            max_iter=100)       # More iterations
```

## Implementation Details

### Newton's Method

For the implicit equation `F(y) = y - y_n - h*f(t, y) = 0`, Newton's method iterates:

```
y^{(k+1)} = y^{(k)} - [J_F]^{-1} * F(y^{(k)})
```

where `J_F = I - h*J_f` and `J_f` is the Jacobian of `f`.

### Jacobian Computation

The Jacobian is computed numerically using finite differences:

```python
J[i,j] ≈ (f_i(y + h*e_j) - f_i(y)) / h
```

### Convergence Criteria

Newton iteration stops when:
- `||F(y)|| < tolerance` (converged), or
- Number of iterations exceeds `max_iter` (failed)

## References

1. **Numerical Methods**:
   - Hairer, E., & Wanner, G. (1996). Solving Ordinary Differential Equations II: Stiff and Differential-Algebraic Problems.
   - Ascher, U. M., & Petzold, L. R. (1998). Computer Methods for Ordinary Differential Equations and Differential-Algebraic Equations.

2. **SIR Model**:
   - Kermack, W. O., & McKendrick, A. G. (1927). A contribution to the mathematical theory of epidemics. Proceedings of the Royal Society of London.

3. **DIRK Methods**:
   - Alexander, R. (1977). Diagonally implicit Runge-Kutta methods for stiff O.D.E.'s. SIAM Journal on Numerical Analysis.

## License

This project is for educational purposes.

## Author

Created for Numerical Programming coursework.

## Acknowledgments

- SciPy for reference solution implementation
- NumPy for numerical computing
- Matplotlib for visualization

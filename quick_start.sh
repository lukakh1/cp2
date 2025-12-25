#!/bin/bash

# Quick Start Guide for cp2 - Numerical ODE Solver Comparison Project
# This script demonstrates how to run the project

echo "=========================================="
echo "CP2 - Numerical ODE Solver Comparison"
echo "=========================================="
echo ""

# Check if we're in the right directory
if [ ! -f "main.py" ]; then
    echo "Error: Please run this script from the cp2 directory"
    echo "Usage: cd /Users/lukakhimshiashvili/Downloads/CP/motion_analysis_system/cp2"
    echo "       bash quick_start.sh"
    exit 1
fi

echo "Step 1: Checking Python installation..."
if command -v python3 &> /dev/null; then
    PYTHON_VERSION=$(python3 --version)
    echo "✓ Found: $PYTHON_VERSION"
else
    echo "✗ Python 3 not found. Please install Python 3.7+"
    exit 1
fi

echo ""
echo "Step 2: Checking required packages..."
REQUIRED_PACKAGES=("numpy" "scipy" "matplotlib" "pandas")
MISSING_PACKAGES=()

for package in "${REQUIRED_PACKAGES[@]}"; do
    if python3 -c "import $package" 2>/dev/null; then
        echo "✓ $package installed"
    else
        echo "✗ $package not installed"
        MISSING_PACKAGES+=("$package")
    fi
done

if [ ${#MISSING_PACKAGES[@]} -gt 0 ]; then
    echo ""
    echo "Installing missing packages..."
    pip3 install "${MISSING_PACKAGES[@]}"
fi

echo ""
echo "Step 3: Running the simulation..."
echo "This will:"
echo "  - Solve the SIR epidemic model"
echo "  - Compare Implicit Euler and DIRK methods"
echo "  - Generate plots and analysis"
echo "  - Save results to results/ directory"
echo ""
echo "Press Enter to continue..."
read

python3 main.py

echo ""
echo "=========================================="
echo "Simulation Complete!"
echo "=========================================="
echo ""
echo "Results saved to:"
echo "  - results/h_0.5/plots/  (plots for step size 0.5)"
echo "  - results/h_0.5/data/   (data files for step size 0.5)"
echo "  - results/h_0.1/plots/  (plots for step size 0.1)"
echo "  - results/h_0.1/data/   (data files for step size 0.1)"
echo ""
echo "To view plots:"
echo "  open results/h_0.1/plots/time_series.png"
echo "  open results/h_0.1/plots/phase_portrait.png"
echo "  open results/h_0.1/plots/errors.png"
echo "  open results/h_0.1/plots/convergence.png"
echo ""
echo "To view data:"
echo "  cat results/h_0.1/data/comparison_table.csv"
echo "  open results/h_0.1/data/results.csv"

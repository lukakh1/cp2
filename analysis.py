"""
Analysis and Visualization Module.

This module provides functions for:
- Plotting time series solutions
- Computing and visualizing errors
- Creating phase portraits
- Generating comparison tables
- Exporting results to CSV
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import pandas as pd
import os


def plot_time_series(results_dict, save_path=None):
    """
    Plot time series S(t), I(t), R(t) for multiple methods.
    
    Parameters:
    -----------
    results_dict : dict
        Dictionary with keys as method names and values as (t, y) tuples
    save_path : str, optional
        Path to save the figure
    """
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    fig.suptitle('Scuba Decompression Model: Tissue Nitrogen Pressure Over Time', 
                 fontsize=16, fontweight='bold')
    
    labels = ['Tissue 1 (5min)', 'Tissue 2 (10min)', 'Tissue 3 (20min)', 
              'Tissue 4 (40min)', 'Tissue 5 (80min)', 'Tissue 6 (120min)']
    colors = plt.cm.tab10(np.linspace(0, 1, len(results_dict)))
    
    for idx, (var_name, ax) in enumerate(zip(labels, axes)):
        for (method_name, (t, y)), color in zip(results_dict.items(), colors):
            # Plot first 3 compartments in first subplot, next 3 in remaining subplots
            if idx == 0:
                ax.plot(t, y[:, 0], label=f'{method_name} - {labels[0]}', 
                       linewidth=2, alpha=0.8, color=color, linestyle='-')
                ax.plot(t, y[:, 1], label=f'{method_name} - {labels[1]}', 
                       linewidth=2, alpha=0.8, color=color, linestyle='--')
            elif idx == 1:
                ax.plot(t, y[:, 2], label=f'{method_name} - {labels[2]}', 
                       linewidth=2, alpha=0.8, color=color, linestyle='-')
                ax.plot(t, y[:, 3], label=f'{method_name} - {labels[3]}', 
                       linewidth=2, alpha=0.8, color=color, linestyle='--')
            else:
                ax.plot(t, y[:, 4], label=f'{method_name} - {labels[4]}', 
                       linewidth=2, alpha=0.8, color=color, linestyle='-')
                ax.plot(t, y[:, 5], label=f'{method_name} - {labels[5]}', 
                       linewidth=2, alpha=0.8, color=color, linestyle='--')
        
        ax.set_ylabel('Nitrogen Pressure (bar)', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='best', fontsize=8)
        
        if idx == len(axes) - 1:
            ax.set_xlabel('Time (minutes)', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Time series plot saved to {save_path}")
    
    plt.close()


def plot_phase_portrait(results_dict, save_path=None):
    """
    Plot phase portrait (S vs I) for multiple methods.
    
    Parameters:
    -----------
    results_dict : dict
        Dictionary with keys as method names and values as (t, y) tuples
    save_path : str, optional
        Path to save the figure
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(results_dict)))
    
    for (method_name, (t, y)), color in zip(results_dict.items(), colors):
        S = y[:, 0]
        I = y[:, 1]
        ax.plot(S, I, label=method_name, linewidth=2, alpha=0.8, color=color)
        # Mark initial point
        ax.plot(S[0], I[0], 'o', color=color, markersize=10, label=f'{method_name} (start)')
    
    ax.set_xlabel('Tissue 1 Pressure (bar)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Tissue 2 Pressure (bar)', fontsize=12, fontweight='bold')
    ax.set_title('Decompression Model: Phase Portrait (Tissue 1 vs Tissue 2)', 
                fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Phase portrait saved to {save_path}")
    
    plt.close()


def plot_errors(error_dict, save_path=None):
    """
    Plot error evolution over time for multiple methods.
    
    Parameters:
    -----------
    error_dict : dict
        Dictionary with keys as method names and values as (t, errors) tuples
        where errors is a dict with 'l2_error' and 'max_error' arrays
    save_path : str, optional
        Path to save the figure
    """
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    fig.suptitle('Error Analysis vs Reference Solution', fontsize=16, fontweight='bold')
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(error_dict)))
    
    # L2 error
    for (method_name, (t, errors)), color in zip(error_dict.items(), colors):
        axes[0].semilogy(t, errors['l2_error'], label=method_name, 
                        linewidth=2, alpha=0.8, color=color)
    
    axes[0].set_ylabel('L2 Error', fontsize=12, fontweight='bold')
    axes[0].grid(True, alpha=0.3, which='both')
    axes[0].legend(loc='best')
    
    # Max error
    for (method_name, (t, errors)), color in zip(error_dict.items(), colors):
        axes[1].semilogy(t, errors['max_error'], label=method_name, 
                        linewidth=2, alpha=0.8, color=color)
    
    axes[1].set_ylabel('Max Error', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Time (days)', fontsize=12, fontweight='bold')
    axes[1].grid(True, alpha=0.3, which='both')
    axes[1].legend(loc='best')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Error plot saved to {save_path}")
    
    plt.close()


def plot_convergence(stats_dict, save_path=None):
    """
    Plot convergence behavior (iterations per step) for multiple methods.
    
    Parameters:
    -----------
    stats_dict : dict
        Dictionary with keys as method names and values as stats dicts
    save_path : str, optional
        Path to save the figure
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(stats_dict)))
    
    for (method_name, stats), color in zip(stats_dict.items(), colors):
        tracker = stats['tracker']
        iterations = tracker.get_iterations_array()
        steps = np.arange(len(iterations))
        
        ax.plot(steps, iterations, label=method_name, linewidth=2, 
               alpha=0.7, color=color, marker='o', markersize=3)
    
    ax.set_xlabel('Step Number', fontsize=12, fontweight='bold')
    ax.set_ylabel('Newton Iterations', fontsize=12, fontweight='bold')
    ax.set_title('Convergence Behavior: Iterations per Step', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Convergence plot saved to {save_path}")
    
    plt.close()


def create_comparison_table(stats_dict, error_dict, execution_times):
    """
    Create a comparison table of methods.
    
    Parameters:
    -----------
    stats_dict : dict
        Dictionary with method names as keys and stats as values
    error_dict : dict
        Dictionary with method names as keys and error dicts as values
    execution_times : dict
        Dictionary with method names as keys and execution times as values
    
    Returns:
    --------
    df : pandas.DataFrame
        Comparison table
    """
    data = []
    
    for method_name in stats_dict.keys():
        stats = stats_dict[method_name]
        errors = error_dict[method_name][1]  # (t, errors) tuple
        exec_time = execution_times[method_name]
        
        conv_stats = stats['tracker'].get_statistics()
        
        row = {
            'Method': method_name,
            'Step Size': f"{stats['step_size']:.4f}",
            'Execution Time (s)': f"{exec_time:.6f}",
            'Avg Iterations': f"{conv_stats['avg_iterations']:.2f}",
            'Max Iterations': f"{conv_stats['max_iterations']}",
            'Failed Steps': f"{conv_stats['failed_steps']}",
            'Mean L2 Error': f"{errors['mean_l2']:.6e}",
            'Final L2 Error': f"{errors['final_l2']:.6e}",
            'Mean Max Error': f"{errors['mean_max']:.6e}",
            'Final Max Error': f"{errors['final_max']:.6e}"
        }
        data.append(row)
    
    df = pd.DataFrame(data)
    return df


def export_to_csv(results_dict, output_path):
    """
    Export all results to a CSV file.
    
    Parameters:
    -----------
    results_dict : dict
        Dictionary with method names as keys and (t, y) tuples as values
    output_path : str
        Path to save the CSV file
    """
    # Combine all results into a single DataFrame
    dfs = []
    
    for method_name, (t, y) in results_dict.items():
        n_compartments = y.shape[1]
        df_dict = {'time': t}
        for i in range(n_compartments):
            df_dict[f'{method_name}_T{i+1}'] = y[:, i]
        df = pd.DataFrame(df_dict)
        dfs.append(df)
    
    # Merge all DataFrames on time
    result_df = dfs[0]
    for df in dfs[1:]:
        result_df = result_df.merge(df, on='time', how='outer')
    
    result_df = result_df.sort_values('time')
    result_df.to_csv(output_path, index=False)
    print(f"Results exported to {output_path}")


def generate_all_plots(results_dict, error_dict, stats_dict, execution_times, output_dir):
    """
    Generate all plots and tables.
    
    Parameters:
    -----------
    results_dict : dict
        Dictionary with method names as keys and (t, y) tuples as values
    error_dict : dict
        Dictionary with method names as keys and (t, errors) tuples as values
    stats_dict : dict
        Dictionary with method names as keys and stats dicts as values
    execution_times : dict
        Dictionary with method names as keys and execution times as values
    output_dir : str
        Directory to save outputs
    """
    # Create output directories
    plots_dir = os.path.join(output_dir, 'plots')
    data_dir = os.path.join(output_dir, 'data')
    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)
    
    print("\n" + "="*70)
    print("GENERATING VISUALIZATIONS AND OUTPUTS")
    print("="*70)
    
    # Time series plot
    plot_time_series(results_dict, 
                    save_path=os.path.join(plots_dir, 'time_series.png'))
    
    # Phase portrait
    plot_phase_portrait(results_dict, 
                       save_path=os.path.join(plots_dir, 'phase_portrait.png'))
    
    # Error plots
    plot_errors(error_dict, 
               save_path=os.path.join(plots_dir, 'errors.png'))
    
    # Convergence plot
    plot_convergence(stats_dict, 
                    save_path=os.path.join(plots_dir, 'convergence.png'))
    
    # Export CSV
    csv_path = os.path.join(data_dir, 'results.csv')
    export_to_csv(results_dict, csv_path)
    
    # Create and display comparison table
    comparison_df = create_comparison_table(stats_dict, error_dict, execution_times)
    
    print("\n" + "="*70)
    print("COMPARISON TABLE")
    print("="*70)
    print(comparison_df.to_string(index=False))
    print("="*70)
    
    # Save comparison table
    table_path = os.path.join(data_dir, 'comparison_table.csv')
    comparison_df.to_csv(table_path, index=False)
    print(f"\nComparison table saved to {table_path}")
    
    print("\n" + "="*70)
    print("ALL OUTPUTS GENERATED SUCCESSFULLY")
    print("="*70)

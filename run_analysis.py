# run_analysis.py
import matplotlib.pyplot as plt
import numpy as np
import time
from simulator import ParkingSimulator

def run_experiment(solver_type, n_cars=20, n_runs=5): # <-- CHANGED (default for function)
    """
    Runs the simulation multiple times in headless mode to gather stats.
    """
    print(f"\n--- Running Experiment: {solver_type.upper()} ---")
    all_costs = []
    all_runtimes = []
    all_convergence_iters = []
    total_successes = 0
    total_runs = 0

    for i in range(n_runs):
        print(f"  Run {i+1}/{n_runs}...")
        sim = ParkingSimulator(n_cars=n_cars, solver_type=solver_type, plot=False)
        stats = sim.run_headless(total_time=200.0)
        
        if stats['solver_runs'] > 0:
            avg_cost = stats['total_cost_assigned'] / stats['success_rate_runs'] if stats['success_rate_runs'] > 0 else 0
            avg_runtime = stats['total_solver_runtime'] / stats['solver_runs']
            avg_conv_iter = np.mean(stats['convergence_iters']) if stats['convergence_iters'] else 0
            
            all_costs.extend(stats['best_costs'])
            all_runtimes.append(avg_runtime)
            all_convergence_iters.append(avg_conv_iter)
            
            total_successes += stats['success_rate_runs']
            total_runs += stats['solver_runs']
        
    if not all_costs:
        print(f"  No successful runs for {solver_type}.")
        return None

    # Aggregate stats
    results = {
        'solver': solver_type,
        'mean_best_cost': np.mean(all_costs),
        'std_best_cost': np.std(all_costs),
        'mean_runtime_s': np.mean(all_runtimes),
        'mean_conv_iter': np.mean(all_convergence_iters),
        'success_rate': total_successes / total_runs if total_runs > 0 else 0
    }
    return results

def print_report(aco_stats, pso_stats):
    """Prints the final comparison report based on your metrics."""
    
    print("\n" + "="*30)
    print("  ACO vs. PSO Comparison Report")
    print("="*30)

    # Find overall best cost for gap calculation
    best_overall_cost = min(aco_stats['mean_best_cost'], pso_stats['mean_best_cost'])

    def calc_gap(cost, best_cost):
        if best_cost <= 0: return 0
        return ((cost - best_cost) / best_cost) * 100.0

    # --- Solution Quality ---
    print("\n## Solution Quality")
    print(f"  Metric              |  ACO                     |  PSO")
    print(f"  --------------------|--------------------------|-------------------------")
    print(f"  Best Cost (Avg)     |  {aco_stats['mean_best_cost']:<24.4f} |  {pso_stats['mean_best_cost']:<24.4f}")
    print(f"  Cost Variance (Std) |  {aco_stats['std_best_cost']:<24.4f} |  {pso_stats['std_best_cost']:<24.4f}")
    
    aco_gap = calc_gap(aco_stats['mean_best_cost'], best_overall_cost)
    pso_gap = calc_gap(pso_stats['mean_best_cost'], best_overall_cost)
    print(f"  Rel. Gap to Best    |  {aco_gap:<24.2f}% |  {pso_gap:<24.2f}%")

    # --- Convergence ---
    print("\n## Convergence")
    print(f"  Metric              |  ACO                     |  PSO")
    print(f"  --------------------|--------------------------|-------------------------")
    print(f"  Iter to Best (Avg)  |  {aco_stats['mean_conv_iter']:<24.2f} |  {pso_stats['mean_conv_iter']:<24.2f}")

    # --- Computational Efficiency ---
    print("\n## Computational Efficiency")
    print(f"  Metric              |  ACO                     |  PSO")
    print(f"  --------------------|--------------------------|-------------------------")
    print(f"  Runtime (Avg, s)    |  {aco_stats['mean_runtime_s']:<24.6f} |  {pso_stats['mean_runtime_s']:<24.6f}")

    # --- Robustness ---
    print("\n## Robustness")
    print(f"  Metric              |  ACO                     |  PSO")
    print(f"  --------------------|--------------------------|-------------------------")
    print(f"  Success Rate        |  {aco_stats['success_rate']:<24.1%} |  {pso_stats['success_rate']:<24.1%}")
    print("="*30)

def run_gui(solver_type='pso'):
    """Runs the visual animation."""
    print(f"\nLaunching GUI with {solver_type.upper()} solver...")
    sim = ParkingSimulator(n_cars=20, solver_type=solver_type, plot=True) # <-- CHANGED
    anim = sim.animate(total_time=120.0)
    plt.show()

if __name__ == "__main__":
    # 1. Run the analysis
    #    We use n_cars=20 for the experiment runs
    aco_results = run_experiment(solver_type='aco', n_cars=20, n_runs=5) 
    pso_results = run_experiment(solver_type='pso', n_cars=20, n_runs=5) 

    # 2. Print the report
    if aco_results and pso_results:
        print_report(aco_results, pso_results)
    else:
        print("Error: Could not gather stats for one or both solvers.")

    # 3. Run the visual demo for ACO
    print("\nStarting ACO visual simulation... (Close window to see PSO)")
    run_gui(solver_type='aco')

    # 4. Run the visual demo for PSO
    print("\nStarting PSO visual simulation...")
    run_gui(solver_type='pso')
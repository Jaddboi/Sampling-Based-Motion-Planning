import argparse
import csv
import time

from pathlib import Path
from state import State
from rrt_planner import RRTPlanner
from rrt_star_planner import RRTStarPlanner
from informed_rrt_star_planner import InformedRRTStarPlanner
from experimental_environments import create_environments, create_scenarios

MAX_STEERING_RADIUS = 30
DEST_REACHED_RADIUS = 50
PLANNERS = {"RRT": RRTPlanner, "RRT*": RRTStarPlanner, "Informed RRT*": InformedRRTStarPlanner}
RESULT_FIELDS = [
    "run_id",
    "environment",
    "scenario",
    "algorithm",
    "seed",
    "max_steps",
    "max_time",
    "steering_radius",
    "goal_radius",
    "success",
    "execution_time",
    "time_to_first_solution",
    "initial_path_length",
    "final_path_length",
    "total_nodes",
    "collision_checks",
    "iterations"
]

CONVERGENCE_FIELDS = [
    "run_id",
    "node_count",
    "elapsed_time",
    "best_path_length"
]

def run_experiment(Planner, world, start_coords, goal_coords, seed, max_steps, max_time):
    """
    Runs a single planning experiment using the given environment, start/destination states, and seed.
    """
    planner = Planner(world, seed=seed)

    # create new states for each experiment
    start = State(start_coords[0], start_coords[1], None)
    goal = State(goal_coords[0], goal_coords[1], None)
    planner.plan(start, goal, max_steps, MAX_STEERING_RADIUS, DEST_REACHED_RADIUS, visualize=False, max_time=max_time)
    return planner

def prep_output_directory(output_dir):
    """
    Creates the output directory and checks for existing results
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "runs.csv"
    convergence_path = output_dir / "convergence.csv"
    if results_path.exists() or convergence_path.exists():
        raise FileExistsError("Results already exist in this directory")
    return results_path, convergence_path

def create_run_id(environment_name, scenario_name, algorithm_name, seed):
    """
    Makes a unique id for an experiment
    """
    return f"{environment_name}_{scenario_name}_{algorithm_name}_{seed}"

def record_result(writer, planner, run_id, environment_name, scenario_name, algorithm_name, seed, max_steps, max_time):
    """
    Records an experiment's configuration and performance metrics
    """
    result = {
        "run_id": run_id,
        "environment": environment_name,
        "scenario": scenario_name,
        "algorithm": algorithm_name,
        "seed": seed,
        "max_steps": max_steps,
        "max_time": max_time,
        "steering_radius": MAX_STEERING_RADIUS,
        "goal_radius": DEST_REACHED_RADIUS}
    result.update(planner.metrics)
    writer.writerow(result)

def record_convergence(writer, planner, run_id):
    """
    Records the best path length throughout an experiment
    """
    for i in range(len(planner.best_lens)):
        writer.writerow({
            "run_id": run_id,
            "node_count": planner.node_counts[i],
            "elapsed_time": planner.elapsed_times[i],
            "best_path_length": planner.best_lens[i]})

def print_progress(completed_runs, total_runs, environment_name, scenario_name, algorithm_name, seed, planner):
    """
    Prints the progress and results of a completed experiment
    """
    print(f"[{completed_runs}/{total_runs}] "
        f"{environment_name} | "
        f"{scenario_name} | "
        f"{algorithm_name} | "
        f"seed={seed} | "
        f"success={planner.metrics['success']} | "
        f"time={planner.metrics['execution_time']:.3f}s",
        flush=True)

def run_benchmark(num_seeds, max_steps, max_time, output_dir):
    """
    Runs all planners across every environment, scenario, and seed.
    """
    environments = create_environments()
    scenarios = create_scenarios()
    results_path, convergence_path = prep_output_directory(output_dir)
    total_runs = len(environments) * len(scenarios) * len(PLANNERS) * num_seeds
    completed_runs = 0
    benchmark_start = time.perf_counter()

    with open(results_path, "w", newline="") as results_file, \
         open(convergence_path, "w", newline="") as convergence_file:

        results_writer = csv.DictWriter(results_file, fieldnames=RESULT_FIELDS)
        convergence_writer = csv.DictWriter(convergence_file, fieldnames=CONVERGENCE_FIELDS)

        results_writer.writeheader()
        convergence_writer.writeheader()

        for environment, world in environments.items():
            for scenario, coordinates in scenarios.items():
                start_coords, goal_coords = coordinates
                for seed in range(num_seeds):
                    for algorithm, Planner in PLANNERS.items():
                        run_id = create_run_id(environment, scenario, algorithm, seed)
                        planner = run_experiment(Planner, world, start_coords, goal_coords, seed, max_steps, max_time)
                        record_result(results_writer, planner, run_id, environment, scenario, algorithm, seed, max_steps, max_time)
                        record_convergence(convergence_writer, planner, run_id)
                        results_file.flush()
                        convergence_file.flush()
                        completed_runs += 1
                        print_progress(completed_runs, total_runs, environment, scenario, algorithm, seed, planner)

    benchmark_time = time.perf_counter() - benchmark_start
    print(f"\nCompleted {completed_runs} experiments")
    print(f"Total benchmark time: {benchmark_time:.2f} seconds")
    print(f"Results saved to: {Path(output_dir)}")

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Benchmark RRT, RRT*, and Informed RRT*")
    parser.add_argument("--seeds", type=int, default=1, help="Number of random seeds")
    parser.add_argument("--steps", type=int, default=5000, help="Maximum number of planning iterations")
    parser.add_argument("--time-limit", type=float, default=None,  help="Maximum planning time in seconds")
    parser.add_argument("--output-dir", type=str, default="results/pilot", help="Directory where the results will be saved")

    args = parser.parse_args()
    if args.seeds <= 0:
        parser.error("The number of seeds must be positive")

    if args.steps <= 0:
        parser.error("The number of steps must be positive")

    if args.time_limit is not None and args.time_limit <= 0:
        parser.error("The time limit must be positive")

    run_benchmark(args.seeds, args.steps, args.time_limit, args.output_dir)
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ALGORITHMS = ["RRT", "RRT*", "Informed RRT*"]
ENVIRONMENTS = ["open_space", "central_obstacle", "narrow_passage", "cluttered", "alternating_walls"]
METRICS = ["final_path_length", "initial_path_length", "execution_time", "time_to_first_solution", "total_nodes", "collision_checks"]
METRIC_LABELS = {
    "final_path_length": "Final Path Length (pixels)",
    "initial_path_length": "Initial Path Length (pixels)",
    "execution_time": "Execution Time (s)",
    "time_to_first_solution": "Time to First Solution (s)",
    "total_nodes": "Total Nodes",
    "collision_checks": "Collision Checks"}

def load_results(directory, time_limit=None):
    """
    Loads the experimental results and convergence history
    """
    # load the csv files into pandas dataframes
    directory = Path(directory)
    runs = pd.read_csv(directory / "runs.csv")
    convergence = pd.read_csv(directory / "convergence.csv")

    # account for the time limit
    if time_limit is not None:
        # don't include convergence records that came after the time limit
        convergence = convergence[convergence["elapsed_time"] <= time_limit]

        final_lengths = convergence.groupby("run_id")["best_path_length"].last()
        initial_lengths = convergence.groupby("run_id")["best_path_length"].first()
        first_times = convergence.groupby("run_id")["elapsed_time"].first()

        # updates the results using the corresponding run IDs
        runs["final_path_length"] = runs["run_id"].map(final_lengths)
        runs["initial_path_length"] = runs["run_id"].map(initial_lengths)
        runs["time_to_first_solution"] = runs["run_id"].map(first_times)

        # marks a run as successful if a solution was found within the time limit
        runs["success"] = runs["final_path_length"].notna()
    return runs, convergence

def calculate_statistics(runs):
    """
    Calculates the success rate, mean, and standard deviation of the metrics for each algorithm
    """
    # group the results by algorithm
    grouped = runs.groupby("algorithm")

    # calculates the number of runs and success rate for each algorithm
    statistics = grouped["success"].agg(["count", "sum", "mean"])

    # renames the columns
    statistics = statistics.rename(columns={"count": "total_runs", "sum": "successful_runs", "mean": "success_rate"})

    # convert the success rate to a percentage
    statistics["success_rate"] *= 100

    # calculate the mean and standard deviation for each metric
    for metric in METRICS:
        statistics[f"{metric}_mean"] = grouped[metric].mean()
        statistics[f"{metric}_std"] = grouped[metric].std()
    return statistics

def plot_success_rates(runs, output_dir):
    """
    Plots the success rates of each algorithm across all experimental environments
    """
    # calculates the success rate for each environment and algorithm
    success_rates = runs.groupby(["environment", "algorithm"])["success"].mean() * 100

    # organizes the success rates into columns for each algorithm
    success_rates = success_rates.unstack()
    success_rates = success_rates.reindex(index=ENVIRONMENTS, columns=ALGORITHMS)

    # makes a bar chart
    success_rates.plot(kind="bar", figsize=(10, 5))
    plt.title("Success Rates by Environment")
    plt.xlabel("Environment")
    plt.ylabel("Success Rate (%)")
    plt.ylim(0, 105)
    plt.xticks(rotation=0)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "success_rates.png", dpi=300)
    plt.close()

def plot_metric(runs, metric, output_dir):
    """
    Plots the distribution of a performance metric for each algorithm across all experimental environments.
    """
    # create a grid of subplots (2 rows, 3 columns)
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))

    # creates a box plot for each environment
    for i in range(len(ENVIRONMENTS)):
        ax = axes.flat[i]
        environment = ENVIRONMENTS[i]
        environment_runs = runs[runs["environment"] == environment]
        data = []

        # gets the metric values for each algorithm
        for algorithm in ALGORITHMS:
            values = environment_runs[environment_runs["algorithm"] == algorithm][metric].dropna()
            data.append(values)

        # creates the box plot
        ax.boxplot(data)
        ax.set_xticks([1, 2, 3])
        ax.set_ylabel(METRIC_LABELS[metric])
        ax.set_xticklabels(ALGORITHMS)
        ax.set_title(environment.replace("_", " ").title())
        ax.grid(axis="y", alpha=0.3)

    # hide the unused subplot
    axes.flat[-1].axis("off")

    fig.suptitle(metric.replace("_", " ").title())
    plt.tight_layout()
    plt.savefig(output_dir / f"{metric}.png", dpi=300)
    plt.close()

def plot_convergence(runs, convergence, output_dir, time_limit=None):
    """
    Plots the average best path length over time for each algorithm across all experimental environments
    """
    # determines the time range for the convergence plots
    if time_limit is None:
        time_limit = runs["execution_time"].max()

    times = np.linspace(0, time_limit, 250)
    paths = {}

    # gets the best path length at each timestamp for every run
    for run_id, history in convergence.groupby("run_id"):
        indices = np.searchsorted(history["elapsed_time"], times, side="right") - 1
        lengths = np.full(len(times), np.nan)
        valid = indices >= 0
        lengths[valid] = history["best_path_length"].to_numpy()[indices[valid]]
        paths[run_id] = lengths
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))

    # creates a convergence plot for each environment
    for i in range(len(ENVIRONMENTS)):
        ax = axes.flat[i]
        environment = ENVIRONMENTS[i]
        environment_runs = runs[runs["environment"] == environment]

        # calculates the average best path length for each algorithm
        for algorithm in ALGORITHMS:
            algorithm_runs = environment_runs[environment_runs["algorithm"] == algorithm]
            data = []
            for run_id in algorithm_runs["run_id"]:
                if run_id in paths:
                    data.append(paths[run_id])

            # calculates the average path length at each timestamp
            if data:
                average = pd.DataFrame(data).mean(axis=0)
                ax.plot(times, average, label=algorithm)

        ax.set_title(environment.replace("_", " ").title())
        ax.set_xlabel("Elapsed Time (s)")
        ax.set_ylabel("Mean Best Path Length (pixels)")
        ax.grid(alpha=0.3)
        ax.legend()

    axes.flat[-1].axis("off")
    fig.suptitle("Path Length Convergence")
    plt.tight_layout()
    plt.savefig(output_dir / "convergence.png", dpi=300)
    plt.close()

def plot_success_over_time(runs, output_dir, time_limit=None):
    """
    Plots the percentage of runs that found a solution over time for each algorithm and environment
    """
    # figure out the time range
    if time_limit is None:
        time_limit = runs["execution_time"].max()
    times = np.linspace(0, time_limit, 250)
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for i in range(len(ENVIRONMENTS)):
        ax = axes.flat[i]
        environment = ENVIRONMENTS[i]
        environment_runs = runs[runs["environment"] == environment]

        # calculates the success rate over time for each algorithm
        for algorithm in ALGORITHMS:
            algorithm_runs = environment_runs[environment_runs["algorithm"] == algorithm]
            first_times = algorithm_runs["time_to_first_solution"]
            success_rates = []

            # calculates the percentage of runs solved by each timestamp
            for t in times:
                successful_runs = (first_times <= t).sum()
                success_rate = successful_runs / len(algorithm_runs) * 100
                success_rates.append(success_rate)
            ax.step(times, success_rates, where="post", label=algorithm)
        ax.set_title(environment.replace("_", " ").title())
        ax.set_xlabel("Elapsed Time (s)")
        ax.set_ylabel("Success Rate (%)")
        ax.set_ylim(0, 105)
        ax.grid(alpha=0.3)
        ax.legend()
    axes.flat[-1].axis("off")
    fig.suptitle("Success Rate Over Time")
    plt.tight_layout()
    plt.savefig(output_dir / "success_over_time.png", dpi=300)
    plt.close()

def compare_algorithms(runs):
    """
    Calculates percentage reductions in performance metrics between algorithms using matching experimental runs
    """
    comparisons = [("RRT", "RRT*"), ("RRT*", "Informed RRT*"), ("RRT", "Informed RRT*")]
    results = []

    # compares each metric
    for metric in METRICS:
        # organizes matching runs into separate algorithm columns
        matched = runs.pivot(index=["environment", "scenario", "seed"], columns="algorithm", values=metric)

        # compares each pair of algorithms
        for reference, candidate in comparisons:

            # removes runs with missing values for either algorithm
            data = matched[[reference, candidate]].dropna()
            reference_mean = data[reference].mean()
            candidate_mean = data[candidate].mean()

            # calculates the percentage reduction
            reduction = (reference_mean - candidate_mean) / reference_mean * 100
            results.append({
                "metric": metric,
                "reference": reference,
                "candidate": candidate,
                "matched_runs": len(data),
                "reference_mean": reference_mean,
                "candidate_mean": candidate_mean,
                "percentage_reduction": reduction})
    return pd.DataFrame(results)

def analyze_results(directory, output_dir, time_limit=None):
    """
    Analyzes the experimental results and generates summary statistics and performance graphs
    """
    # creates the output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    runs, convergence = load_results(directory, time_limit)

    # calculates and saves the overall statistics
    statistics = calculate_statistics(runs)
    statistics.to_csv(output_dir / "statistics.csv")

    # calculates and saves the overall algorithm comparisons
    comparisons = compare_algorithms(runs)
    comparisons.to_csv(output_dir / "comparisons.csv", index=False)

    # calculates and saves the statistics for each environment
    for environment in ENVIRONMENTS:
        environment_runs = runs[runs["environment"] == environment]
        environment_statistics = calculate_statistics(environment_runs)
        environment_statistics.to_csv(output_dir / f"{environment}_statistics.csv")

        # calculates and saves the algorithm comparisons for each environment
        environment_comparisons = compare_algorithms(environment_runs)
        environment_comparisons.to_csv(output_dir / f"{environment}_comparisons.csv", index=False)
    plot_success_rates(runs, output_dir)
    for metric in METRICS:
        plot_metric(runs, metric, output_dir)
    plot_convergence(runs, convergence, output_dir, time_limit)
    print(f"Analysis saved to {output_dir}")

if __name__ == "__main__":
    analyze_results("results/full_iterations", "results/analysis/fixed_iterations")
    analyze_results("results/full_time", "results/analysis/fixed_time", time_limit=2)
    print("Analysis complete")
    
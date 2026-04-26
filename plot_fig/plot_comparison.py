import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

from draw_utils import (
    METHOD_COLORS,
    common_shape,
    estimated_state,
    labels_for_environment,
    load_result_files,
    ordered_methods,
    per_run_rmse,
    save_summary_csv,
    state_error,
    state_rmse,
    true_state,
)


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DEFAULT_RESULTS_DIR = REPO_ROOT / "results"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "figures"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot method comparisons from saved filtering results."
    )
    parser.add_argument(
        "environment",
        help="Environment name under results/, for example Localization or Oscillator.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Directory containing saved experiment results.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where comparison figures will be saved.",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        help="Optional method list to plot. Defaults to all available methods.",
    )
    parser.add_argument(
        "--mc-index",
        type=int,
        default=0,
        help="Monte Carlo run index used for trajectory and error plots.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        help="Optional maximum number of time steps to plot.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=200,
        help="Figure DPI.",
    )
    return parser.parse_args()


def configure_matplotlib():
    available_fonts = {font.name for font in font_manager.fontManager.ttflist}
    preferred_font = "Times New Roman" if "Times New Roman" in available_fonts else "DejaVu Sans"
    plt.rcParams["font.family"] = preferred_font
    plt.rcParams["mathtext.fontset"] = "stix"
    plt.rcParams["mathtext.rm"] = preferred_font
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.3


def method_color(method):
    return METHOD_COLORS.get(method, None)


def save_rmse_boxplot(output_dir, env_name, data_files, methods, steps, dim_x, dpi):
    rmse_values = [per_run_rmse(data_files[method], steps, dim_x) for method in methods]
    means = [float(np.mean(values)) for values in rmse_values]

    fig, ax = plt.subplots(figsize=(8, 5))
    box = ax.boxplot(rmse_values, patch_artist=True, showfliers=False)
    for patch, method in zip(box["boxes"], methods):
        color = method_color(method)
        if color is not None:
            patch.set_facecolor(color)
            patch.set_alpha(0.35)
    for median in box["medians"]:
        median.set_color("black")

    ax.plot(
        range(1, len(means) + 1),
        means,
        marker="o",
        linestyle="--",
        color="red",
        linewidth=2,
        label="Mean",
    )
    ax.set_xticks(range(1, len(methods) + 1), methods)
    ax.set_ylabel("Root Mean Square Error")
    ax.set_title(f"{env_name}: RMSE Distribution")
    ax.legend()
    fig.tight_layout()
    path = output_dir / "rmse_boxplot.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def save_state_rmse_plots(output_dir, env_name, data_files, methods, labels, steps, dpi):
    paths = []
    x_axis = np.arange(steps)
    for state_index, label in enumerate(labels):
        fig, ax = plt.subplots(figsize=(8, 5))
        for method in methods:
            ax.plot(
                x_axis,
                state_rmse(data_files[method], state_index, steps),
                label=method,
                color=method_color(method),
                linewidth=2,
            )
        ax.set_xlabel("Step")
        ax.set_ylabel(f"{label} RMSE")
        ax.set_title(f"{env_name}: {label} RMSE")
        ax.set_xlim(0, max(steps - 1, 1))
        ax.set_ylim(bottom=0)
        ax.legend()
        fig.tight_layout()
        path = output_dir / f"rmse_state_{state_index + 1}.png"
        fig.savefig(path, dpi=dpi)
        plt.close(fig)
        paths.append(path)
    return paths


def save_error_plots(output_dir, env_name, data_files, methods, labels, mc_index, steps, dpi):
    paths = []
    x_axis = np.arange(steps)
    for state_index, label in enumerate(labels):
        fig, ax = plt.subplots(figsize=(8, 5))
        for method in methods:
            ax.plot(
                x_axis,
                state_error(data_files[method], mc_index, state_index, steps),
                label=method,
                color=method_color(method),
                linewidth=2,
            )
        ax.axhline(0, linestyle="-.", color="black", linewidth=1, alpha=0.5)
        ax.set_xlabel("Step")
        ax.set_ylabel(f"{label} Error")
        ax.set_title(f"{env_name}: {label} Error")
        ax.set_xlim(0, max(steps - 1, 1))
        ax.legend()
        fig.tight_layout()
        path = output_dir / f"error_state_{state_index + 1}.png"
        fig.savefig(path, dpi=dpi)
        plt.close(fig)
        paths.append(path)
    return paths


def save_trajectory_plots(output_dir, env_name, data_files, methods, labels, mc_index, steps, dpi):
    paths = []
    x_axis = np.arange(steps)
    for state_index, label in enumerate(labels):
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(
            x_axis,
            true_state(data_files, methods, mc_index, state_index, steps),
            label="True",
            color="black",
            linewidth=2,
        )
        for method in methods:
            ax.plot(
                x_axis,
                estimated_state(data_files[method], mc_index, state_index, steps),
                label=method,
                color=method_color(method),
                linewidth=1.8,
            )
        ax.set_xlabel("Step")
        ax.set_ylabel(label)
        ax.set_title(f"{env_name}: {label} Trajectory")
        ax.set_xlim(0, max(steps - 1, 1))
        ax.legend()
        fig.tight_layout()
        path = output_dir / f"trajectory_state_{state_index + 1}.png"
        fig.savefig(path, dpi=dpi)
        plt.close(fig)
        paths.append(path)
    return paths


def main():
    args = parse_args()
    configure_matplotlib()

    env_name = args.environment
    result_dir = args.results_dir / env_name
    output_dir = args.output_dir / env_name
    output_dir.mkdir(parents=True, exist_ok=True)

    data_files = load_result_files(result_dir)
    methods = ordered_methods(data_files, args.methods)
    n_exp, steps, dim_x = common_shape(data_files, methods)
    if args.max_steps is not None:
        steps = min(steps, args.max_steps)
    mc_index = min(max(args.mc_index, 0), n_exp - 1)
    labels = labels_for_environment(env_name, dim_x)

    saved_paths = []
    saved_paths.append(save_summary_csv(output_dir, data_files, methods, steps, dim_x))
    saved_paths.append(save_rmse_boxplot(output_dir, env_name, data_files, methods, steps, dim_x, args.dpi))
    saved_paths.extend(save_state_rmse_plots(output_dir, env_name, data_files, methods, labels, steps, args.dpi))
    saved_paths.extend(save_error_plots(output_dir, env_name, data_files, methods, labels, mc_index, steps, args.dpi))
    saved_paths.extend(save_trajectory_plots(output_dir, env_name, data_files, methods, labels, mc_index, steps, args.dpi))

    print(f"Loaded methods: {', '.join(methods)}")
    print(f"Saved {len(saved_paths)} files to: {output_dir}")


if __name__ == "__main__":
    main()

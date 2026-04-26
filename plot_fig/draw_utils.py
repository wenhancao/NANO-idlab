import csv
from pathlib import Path

import numpy as np


METHOD_ORDER = ["KF", "EKF", "UKF", "IEKF", "PLF", "NANO"]

METHOD_COLORS = {
    "KF": "lightblue",
    "EKF": "#8ecae6",
    "UKF": "C0",
    "IEKF": "C1",
    "PLF": "C2",
    "NANO": "C3",
}

STATE_LABELS = {
    "Oscillator": [r"$x_1$", r"$x_2$"],
    "Localization": [r"$p_x$", r"$p_y$", r"$\phi$"],
    "SequenceForcasting": [r"$x_1$", r"$x_2$"],
    "GrowthModel": [r"$x_1$", r"$x_2$", r"$x_3$"],
}


def load_result_files(result_dir):
    result_dir = Path(result_dir)
    data_files = {}
    if not result_dir.exists():
        raise FileNotFoundError(f"Result directory does not exist: {result_dir}")

    for method_dir in sorted(result_dir.iterdir()):
        data_path = method_dir / "data.npz"
        if method_dir.is_dir() and data_path.exists():
            data_files[method_dir.name] = np.load(data_path)

    if not data_files:
        raise ValueError(f"No method result folders with data.npz found in: {result_dir}")
    return data_files


def ordered_methods(data_files, requested_methods=None):
    available = set(data_files)
    if requested_methods:
        missing = [name for name in requested_methods if name not in available]
        if missing:
            raise ValueError(f"Missing result data for methods: {', '.join(missing)}")
        return requested_methods

    known = [name for name in METHOD_ORDER if name in available]
    extra = sorted(available - set(known))
    return known + extra


def common_shape(data_files, methods):
    n_exp = min(data_files[name]["x_mc"].shape[0] for name in methods)
    steps = min(data_files[name]["x_mc"].shape[1] for name in methods)
    dim_x = min(data_files[name]["x_mc"].shape[2] for name in methods)
    return n_exp, steps, dim_x


def labels_for_environment(env_name, dim_x):
    labels = STATE_LABELS.get(env_name)
    if labels is None or len(labels) < dim_x:
        return [rf"$x_{index + 1}$" for index in range(dim_x)]
    return labels[:dim_x]


def per_run_rmse(data, steps, dim_x):
    error = data["x_mc"][:, :steps, :dim_x] - data["x_hat_mc"][:, :steps, :dim_x]
    return np.sqrt(np.mean(error**2, axis=(1, 2)))


def state_rmse(data, state_index, steps):
    error = data["x_mc"][:, :steps, state_index] - data["x_hat_mc"][:, :steps, state_index]
    return np.sqrt(np.mean(error**2, axis=0))


def state_error(data, mc_index, state_index, steps):
    return (
        data["x_mc"][mc_index, :steps, state_index]
        - data["x_hat_mc"][mc_index, :steps, state_index]
    )


def true_state(data_files, methods, mc_index, state_index, steps):
    reference = data_files[methods[0]]
    return reference["x_mc"][mc_index, :steps, state_index]


def estimated_state(data, mc_index, state_index, steps):
    return data["x_hat_mc"][mc_index, :steps, state_index]


def save_summary_csv(output_dir, data_files, methods, steps, dim_x):
    output_path = Path(output_dir) / "summary.csv"
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["method", "mean_rmse", "std_rmse"])
        for method in methods:
            rmse = per_run_rmse(data_files[method], steps, dim_x)
            writer.writerow([method, float(np.mean(rmse)), float(np.std(rmse))])
    return output_path

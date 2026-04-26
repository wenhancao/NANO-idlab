#!/usr/bin/env python3
import importlib.util
import sys
from pathlib import Path
from typing import Optional

import numpy as np


REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

REQUIRED_PACKAGES = {
    "autograd": "autograd",
    "filterpy": "filterpy",
    "hydra": "hydra-core",
    "matplotlib": "matplotlib",
    "omegaconf": "hydra-core",
    "pandas": "pandas",
    "scipy": "scipy",
    "seaborn": "seaborn",
    "tqdm": "tqdm",
}


def check_dependencies() -> None:
    missing = [
        package_name
        for import_name, package_name in REQUIRED_PACKAGES.items()
        if importlib.util.find_spec(import_name) is None
    ]
    if not missing:
        return

    unique_missing = ", ".join(sorted(set(missing)))
    raise SystemExit(
        "Missing required Python packages: "
        f"{unique_missing}\n"
        "Install project dependencies with:\n"
        "  python -m pip install -r requirements.txt\n"
        "If you use the provided virtual environment, run:\n"
        "  source .venv/bin/activate\n"
        "  python -m pip install -r requirements.txt"
    )


check_dependencies()

from experiments.run import run_filter
from experiments.save_and_plot import save_per_exp

import hydra
from omegaconf import DictConfig, OmegaConf

MODEL_NAME_ALIASES = {
    "growth": "GrowthModel",
    "growthmodel": "GrowthModel",
    "growth_model": "GrowthModel",
    "localization": "Localization",
    "oscillator": "Oscillator",
    "sequence": "SequenceForcasting",
    "sequence_forcasting": "SequenceForcasting",
    "sequenceforecasting": "SequenceForcasting",
    "sequence_forecasting": "SequenceForcasting",
}

FILTER_NAME_ALIASES = {
    "ekf": "EKF",
    "iekf": "IEKF",
    "kf": "KF",
    "nano": "NANO",
    "plf": "PLF",
    "ukf": "UKF",
}

ENVIRONMENT_CONFIG_ALIASES = {
    "growth": "growth_model",
    "growthmodel": "growth_model",
    "growth_model": "growth_model",
    "localization": "localization",
    "oscillator": "oscillator",
    "sequence": "sequence_forcasting",
    "sequence_forcasting": "sequence_forcasting",
    "sequenceforecasting": "sequence_forcasting",
    "sequence_forecasting": "sequence_forcasting",
}

INTERNAL_HYDRA_OVERRIDES = (
    "hydra.run.dir=.",
    "hydra.output_subdir=null",
    "hydra.job.chdir=false",
    "hydra/job_logging=disabled",
    "hydra/hydra_logging=disabled",
)


def canonical_model_name(name: str) -> str:
    if name in MODEL_NAME_ALIASES.values():
        return name
    try:
        return MODEL_NAME_ALIASES[name.replace("-", "_").lower()]
    except KeyError as exc:
        raise ValueError(f"Unsupported model name: {name}") from exc


def canonical_filter_name(name: str) -> str:
    if name in FILTER_NAME_ALIASES.values():
        return name
    try:
        return FILTER_NAME_ALIASES[name.lower()]
    except KeyError as exc:
        raise ValueError(f"Unsupported filter name: {name}") from exc


def require_mapping(config: dict, section_name: str) -> dict:
    section = config.get(section_name)
    if not isinstance(section, dict):
        raise ValueError(f"`{section_name}` must be a mapping in the Hydra config.")
    return section


def require_key(section: dict, section_name: str, key: str):
    if key not in section:
        raise ValueError(f"`{section_name}.{key}` is required in the Hydra config.")
    return section[key]


def resolve_result_dir(result_dir: Optional[str]) -> Optional[str]:
    if result_dir is None:
        return None
    resolved = Path(result_dir)
    if not resolved.is_absolute():
        resolved = (REPO_ROOT / resolved).resolve()
    return str(resolved)


def infer_control_mode(control_cfg: dict) -> str:
    if "mode" in control_cfg:
        return str(control_cfg["mode"]).lower()
    if "values" in control_cfg:
        return "values"
    if "expression" in control_cfg or "expressions" in control_cfg:
        return "expressions"
    return "none"

def evaluate_expression(expr: str, steps: int):
    t = np.arange(1, steps + 1)
    safe_globals = {
        "__builtins__": {},
        "np": np,
        "t": t,
        "pi": np.pi,
        "sin": np.sin,
        "cos": np.cos,
    }
    value = eval(expr, safe_globals, {})
    return np.asarray(value, dtype=float)


def build_control_input(control_cfg: dict, steps: int):
    mode = infer_control_mode(control_cfg)

    if mode == "none":
        return None

    if mode == "values":
        values = np.asarray(control_cfg.get("values"), dtype=float)
        if values.shape[0] != steps:
            raise ValueError(
                f"`control.values` must have length {steps}, got {values.shape[0]}."
            )
        return values

    if mode == "expressions":
        expressions = control_cfg.get("expressions", control_cfg.get("expression"))
        if expressions is None:
            raise ValueError("`control.expressions` is required when mode is `expressions`.")
        if isinstance(expressions, str):
            values = evaluate_expression(expressions, steps)
        else:
            values = np.stack([evaluate_expression(expr, steps) for expr in expressions], axis=1)

        if values.shape[0] != steps:
            raise ValueError(
                f"`control.expressions` must produce length {steps}, got {values.shape[0]}."
            )
        return values

    raise ValueError(f"Unsupported control mode: {mode}")


def apply_internal_hydra_overrides(argv: list[str]) -> None:
    """Keep Hydra runtime behavior out of user-facing experiment configs."""
    existing_keys = {arg.split("=", 1)[0] for arg in argv[1:] if "=" in arg}
    for override in INTERNAL_HYDRA_OVERRIDES:
        key = override.split("=", 1)[0]
        if key not in existing_keys:
            argv.append(override)


def environment_config_dir(name: str) -> Path:
    env_key = name.replace("-", "_").lower()
    env_dir_name = ENVIRONMENT_CONFIG_ALIASES.get(env_key, env_key)
    return REPO_ROOT / "configs" / "experiment" / env_dir_name


def get_experiment_override(argv: list[str]) -> Optional[str]:
    for arg in argv[1:]:
        if arg.startswith("experiment="):
            return arg.split("=", 1)[1]
    return None


def is_environment_batch_request(argv: list[str]) -> bool:
    experiment_override = get_experiment_override(argv)
    if not experiment_override:
        return False
    return environment_config_dir(experiment_override).is_dir()


def user_dotlist_overrides(argv: list[str]) -> list[str]:
    overrides = []
    for arg in argv[1:]:
        if arg.startswith("experiment="):
            continue
        if arg.startswith("hydra.") or arg.startswith("hydra/"):
            continue
        if "=" in arg:
            overrides.append(arg)
    return overrides


def has_result_dir_override(overrides: list[str]) -> bool:
    return any(arg.startswith("experiment.result_dir=") for arg in overrides)


def load_config_file(config_path: Path, overrides: list[str]) -> dict:
    cfg = OmegaConf.load(config_path)
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
    config = OmegaConf.to_container(cfg, resolve=True)
    if not isinstance(config, dict):
        raise ValueError(f"Config must resolve to a mapping: {config_path}")
    return config


def expand_batch_result_dir(config: dict) -> None:
    experiment_cfg = require_mapping(config, "experiment")
    result_dir = experiment_cfg.get("result_dir")
    if result_dir is None:
        return
    model_name = canonical_model_name(str(require_key(experiment_cfg, "experiment", "model_name")))
    filter_name = canonical_filter_name(str(require_key(experiment_cfg, "experiment", "filter_name")))
    experiment_cfg["result_dir"] = str(Path(result_dir) / model_name / filter_name)


def run_environment_batch(argv: list[str]) -> bool:
    if not is_environment_batch_request(argv):
        return False

    experiment_override = get_experiment_override(argv)
    if experiment_override is None:
        return False

    config_dir = environment_config_dir(experiment_override)
    config_paths = sorted(path for path in config_dir.glob("*.yaml") if path.stem != "template")
    if not config_paths:
        raise SystemExit(f"No experiment configs found in: {config_dir}")

    overrides = user_dotlist_overrides(argv)
    append_filter_to_result_dir = has_result_dir_override(overrides)
    print(f"Running {len(config_paths)} experiments from {config_dir.relative_to(REPO_ROOT)}")

    for index, config_path in enumerate(config_paths, start=1):
        config = load_config_file(config_path, overrides)
        if append_filter_to_result_dir:
            expand_batch_result_dir(config)
        experiment_cfg = require_mapping(config, "experiment")
        model_name = require_key(experiment_cfg, "experiment", "model_name")
        filter_name = require_key(experiment_cfg, "experiment", "filter_name")
        print(f"\n[{index}/{len(config_paths)}] {model_name} / {filter_name}")
        run_from_config(config)

    return True


def build_effective_config(config: dict) -> dict:
    experiment_cfg = require_mapping(config, "experiment")
    model_name = canonical_model_name(str(require_key(experiment_cfg, "experiment", "model_name")))
    filter_name = canonical_filter_name(str(require_key(experiment_cfg, "experiment", "filter_name")))

    experiment = {
        "model_name": model_name,
        "filter_name": filter_name,
        "random_seed": int(require_key(experiment_cfg, "experiment", "random_seed")),
        "N_exp": int(require_key(experiment_cfg, "experiment", "N_exp")),
        "steps": int(require_key(experiment_cfg, "experiment", "steps")),
        "result_dir": resolve_result_dir(experiment_cfg.get("result_dir")),
    }

    initial_cfg = require_mapping(config, "initial")
    x_hat0 = np.asarray(require_key(initial_cfg, "initial", "x_hat0"), dtype=float)

    control_cfg = require_mapping(config, "control")

    filter_cfg = require_mapping(config, "filter")
    filter_params = dict(filter_cfg)

    return {
        "experiment": experiment,
        "initial": {"x_hat0": x_hat0},
        "control": control_cfg,
        "filter": filter_params,
    }


def run_from_config(config: dict) -> None:
    effective = build_effective_config(config)
    experiment = effective["experiment"]

    np.random.seed(experiment["random_seed"])

    control_input = build_control_input(effective["control"], experiment["steps"])
    data_dict = run_filter(
        experiment["N_exp"],
        experiment["steps"],
        experiment["model_name"],
        experiment["filter_name"],
        effective["initial"]["x_hat0"],
        effective["filter"],
        control_input,
    )

    args_dict = dict(experiment)
    args_dict["control_mode"] = infer_control_mode(effective["control"])

    save_per_exp(data_dict, args_dict, effective["filter"])

@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    config = OmegaConf.to_container(cfg, resolve=True)
    if not isinstance(config, dict):
        raise ValueError("Hydra config must resolve to a mapping.")
    run_from_config(config)


if __name__ == "__main__":
    apply_internal_hydra_overrides(sys.argv)
    if not run_environment_batch(sys.argv):
        main()

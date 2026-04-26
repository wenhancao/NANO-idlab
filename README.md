# Natural Gradient Gaussian Approximation (NANO) Filter

This is the official python code for the paper "Nonlinear Bayesian Filtering with Natural Gradient Gaussian Approximation". 
Please contact the author of the code at wenhan_cao@outlook.com.

## Citation

If you find this repository useful, please cite:

- W. Cao, T. Zhang, Z. Sun, C. Liu, S. S. Yau and S. E. Li. Nonlinear Bayesian Filtering with Natural Gradient Gaussian Approximation. IEEE Trans on Pattern Analysis and Machine Intelligence, 2026 (online in arXiv, Oct 2024)
- W. Cao, T. Zhang and S. E. Li. Algorithm Design and Comparative Test of Natural Gradient Gaussian Approximation Filter. IFAC Modeling Estimation and Control Conference (MECC), Pittsburgh, USA, 2025
- T. Zhang, W. Cao and S. E. Li. Natural Gradient Gaussian Approximation Filter with Positive Definiteness Guarantee. American Control Conference (ACC), New Orleans, USA, 2026

## Installation

1. Enter the project directory.

```bash
cd NANO-idlab
```

2. Create a virtual environment and install the dependencies.

```bash
bash setup_venv.sh
source .venv/bin/activate
```

Python 3.9 or newer is recommended.

If the virtual environment already exists, make sure the dependencies are installed:

```bash
python -m pip install -r requirements.txt
```

## Running Experiments

Run an experiment with the provided experiment configs.

```bash
python run_experiment.py
python run_experiment.py experiment=localization/nano
python run_experiment.py experiment=localization
python run_experiment.py experiment=localization/nano experiment.N_exp=10 experiment.steps=100 filter.lr=0.5
```

Use `experiment=<environment>/<filter>` to run one config. Use
`experiment=<environment>` to run every config under that environment folder, such as
all filters in `configs/experiment/localization/`.

For batch runs, a custom result directory is treated as the result root:

```bash
python run_experiment.py experiment=oscillator experiment.result_dir=results
```

This saves files under `results/Oscillator/<Filter>/`, which can be used directly by
the comparison plotting script.

`run_experiment.py` is the only supported experiment entrypoint in this repository.
Hydra is used internally for config loading and command-line overrides; users usually
only need to edit files under `configs/experiment/`.

## Plotting Comparisons

After running several filters for the same environment, plot their comparison from
the saved `results/` directory:

```bash
python plot_fig/plot_comparison.py Localization
python plot_fig/plot_comparison.py Oscillator --methods EKF UKF NANO
```

The figures and `summary.csv` will be saved to `figures/<Environment>/`.
The script automatically loads every available method folder containing `data.npz`,
for example:

```text
results/Localization/EKF/data.npz
results/Localization/UKF/data.npz
results/Localization/NANO/data.npz
```

## Experiment Configs

Each experiment config lives directly in `configs/experiment/`, for example:

```text
configs/experiment/growth_model/ekf.yaml
configs/experiment/localization/nano.yaml
configs/experiment/oscillator/ukf.yaml
```

To create your own config, copy [configs/experiment/template.yaml](/home/svu/wenhan/NANO-idlab/configs/experiment/template.yaml) to a new file under `configs/experiment/`, then run it with the Hydra config path without the `.yaml` suffix:

```bash
python run_experiment.py experiment=your_config_name
python run_experiment.py experiment=your_folder/your_config_name
```

The user-facing config keeps only the experiment settings:
- `experiment`: model, filter, random seed, number of runs, number of steps, result directory
- `initial`: initial filter estimate
- `filter`: algorithm-specific parameters
- `control`: optional control input

The `control` section is fully config-driven:
- `mode: none` for models without control input
- `mode: expressions` for formula-based inputs using `t`, `pi`, `sin`, `cos`, and `np`
- `mode: values` for explicitly listed input arrays

## Adding a New Environment

1. Please prepare the state transition function, measurement function, and the Jacobian matrix of the measurement function, and place them in a new Python file within the environ/ folder. You can refer to the writing style of other models in this folder. The parameters needed for model include

```python
# In environ/your_model.py
self.dim_x = 3  # State dimension
self.dim_y = 3  # Observation dimension
self.P0 = np.eye(self.dim_x) * 5  # Initial state covariance
self.m0 = np.array([5., 5., 5.])  # Initial state mean
```

2. The filter/ directory does not need to be modified in any way and can be directly instantiated through the model.

```python
from filter import EKF, NANO, UKF
from environ import your_model
model = your_model()
filter = NANO(model, **args)  # args contains any additional filter parameters
```

3. The data required to run the filter includes the control input u and measurements y.

```python
for i in range(1, steps):
  filter.predict(u)
  filter.update(y)
  x_hat_list.append(filter.x)  # State estimate at each time step
```

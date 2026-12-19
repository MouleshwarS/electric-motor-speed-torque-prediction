# Electric Motor Speed/Torque Prediction
Designed ML and Deep Learning models with optimal hyperparameters to predict the speed and torque of a permanent magnet synchronous motor (PMSM) using its operational parameters as features, and built interactive Gradio apps for real-time inference.

## Repository Structure

<details>
<summary><b>Click to expand the repository structure</b></summary>

<br>

- **`notebooks/`**
  - `EM_Data_EDA.ipynb` — Exploratory data analysis and feature correlation study of the PMSM sensor dataset.
  - **`speed_prediction/`** — Benchmarking notebooks (`LR`, `EN`, `SGDR`, `DTR`, `RFR`, `HGBR`, `PyTorch_NN`) for motor speed prediction.
  - **`torque_prediction/`** — Benchmarking notebooks (`LR`, `EN`, `SGDR`, `DTR`, `RFR`, `HGBR`, `PyTorch_NN`) for motor torque prediction.
- **`speed-torque-app/`** — Standalone Gradio web applications (`speed-pred-app.py`, `torque-pred-app.py`), dependency manifest (`requirements.txt`), trained PyTorch Neural Network weights (`.pth`), and `StandardScaler` preprocessing artifacts (`.joblib`).

</details>

## Dataset Description
The dataset contains continuous-valued sensor measurements capturing the operational parameters of a permanent magnet synchronous motor (PMSM), including *d*-*q* axis voltages and currents, internal component temperatures (stator winding, tooth, yoke, and permanent magnet), and ambient/coolant temperatures, along with corresponding speed and torque measurements.

[Electric Motor Temperature (Kaggle)](https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature)

<table>
<thead>
  <tr>
    <th align="center" colspan="2">Generic Description</th>
  </tr>
</thead>
<tbody>
  <tr>
    <td align="center">Number of samples</td>
    <td align="center"><code>1,330,816</code></td>
  </tr>
  <tr>
    <td align="center">Total attributes</td>
    <td align="center"><code>13</code></td>
  </tr>
  <tr>
    <td align="center">Input features</td>
    <td align="center"><code>11</code> (d-q voltages/currents, component &amp; ambient/coolant temperatures)</td>
  </tr>
  <tr>
    <td align="center">Target variable</td>
    <td align="center"><code>motor_speed</code> (rpm) / <code>torque</code> (Nm)</td>
  </tr>
</tbody>
</table>

During preprocessing, the `profile_id` session identifier and the alternate target column (`torque` for speed prediction, `motor_speed` for torque prediction) were excluded. The remaining data was partitioned into **70% training** (931,571 samples), **15% validation** (199,622 samples), and **15% test** (199,623 samples) subsets, with input features standardized via `StandardScaler` fitted exclusively on the training set.

## Models Evaluated
For all tuned classical ML models, optimal hyperparameters were selected by evaluating candidate configurations (`ParameterGrid`) directly on the validation subset. Detailed metrics (**MSE**, **RMSE**, **MAE**, and **R² Score**) for each subset along with actual-vs-predicted visualizations are documented inside each model's notebook.

- **Linear Regression**
- **Elastic Net** *(with target standardization via `TransformedTargetRegressor`)*
- **Stochastic Gradient Descent (SGD) Regressor** *(with target standardization via `TransformedTargetRegressor`)*
- **Decision Tree Regressor**
- **Random Forest Regressor**
- **Histogram-Based Gradient Boosting Regressor**
- **PyTorch Neural Network** *(feedforward MLP with Batch Normalization and ReLU hidden layers, trained via mini-batch gradient descent to power the Gradio inference apps)*

## Interactive Gradio Applications
The `speed-torque-app/` directory contains two standalone Gradio web applications (`speed-pred-app.py` and `torque-pred-app.py`), each providing three analytical modes:
- **Interactive Operating-Point Simulator:** Adjust operational sensor sliders in real time to predict motor speed (rpm) or torque (Nm), inspect an operating-envelope gauge, and view live derived physical telemetry cards ($|V|$, $|I|$, active electrical power, mechanical shaft power, torque-per-ampere, and rotor–coolant $\Delta T$).
- **Operating-Parameter Sensitivity Sweep:** Sweep any selected operating feature across its full range while holding all other parameters fixed at their current simulator values.
- **Batch CSV Telemetry Evaluator:** Upload telemetry CSV files to export batch predictions, compute evaluation metrics (**MSE**, **RMSE**, **MAE**, **$R^2$**) when ground-truth labels are present, and inspect multi-panel trace, parity, and residual diagnostic plots.

### Running Locally
```bash
cd speed-torque-app
pip install -r requirements.txt

# Launch the Motor Speed Predictor
python speed-pred-app.py

# Launch the Motor Torque Predictor
python torque-pred-app.py

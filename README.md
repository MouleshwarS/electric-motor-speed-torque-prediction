# Electric Motor Speed/Torque Prediction
Designed ML and Deep Learning models with optimal hyperparameters to predict the speed and torque of a permanent magnet synchronous motor (PMSM) using its operational parameters as features, and built interactive Gradio apps for real-time inference.

## Repository Structure
- `EM_Data_EDA.ipynb` — Exploratory data analysis and feature correlation study of the PMSM sensor dataset.
- `notebooks/speed_prediction/` — Benchmarking notebooks (`LR`, `EN`, `SGDR`, `DTR`, `RFR`, `HGBR`, `PyTorch_NN`) and interactive Gradio app (`Speed_Prediction_Gradio.ipynb`) for motor speed prediction.
- `notebooks/torque_prediction/` — Benchmarking notebooks (`LR`, `EN`, `SGDR`, `DTR`, `RFR`, `HGBR`, `PyTorch_NN`) and interactive Gradio app (`Torque_Prediction_Gradio.ipynb`) for motor torque prediction.
- `saved_models/` — Trained PyTorch Neural Network weights (`.pth`) and `StandardScaler` preprocessing files (`.joblib`) used for Gradio deployment.

## Dataset Description
The dataset contains continuous-valued sensor measurements capturing the operational parameters of a permanent magnet synchronous motor (PMSM), including voltage and current components, motor component temperatures, and ambient/coolant temperatures, along with corresponding values for speed and torque.
- **Title:** Electric Motor Temperature
- **URL:** https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature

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
    <td align="center">Number of attributes</td>
    <td align="center"><code>13</code></td>
  </tr>
  <tr>
    <td align="center">Input features</td>
    <td align="center"><code>11</code> (voltage and current components, temperature etc.)</td>
  </tr>
  <tr>
    <td align="center">Target variable</td>
    <td align="center"><code>motor_speed</code> (rpm) / <code>torque</code> (Nm)</td>
  </tr>
</tbody>
</table>

During preprocessing, the `profile_id` column was dropped since it only identifies the recording session. The remaining data was partitioned into **70% training** (931,571 samples), **15% validation** (199,622 samples), and **15% test** (199,623 samples) subsets, and input features were standardized via `StandardScaler` fitted exclusively on the training set.

## Models Evaluated
For all tuned classical ML models, optimal hyperparameters were selected by evaluating candidate configurations (`ParameterGrid`) directly on the validation subset. Detailed metrics (**MSE**, **RMSE**, **MAE**, and **R² Score**) for each subset along with actual-vs-predicted visualizations are documented inside each model's notebook.

- **Linear Regression**
- **Elastic Net** *(with target standardization via `TransformedTargetRegressor`)*
- **Stochastic Gradient Descent (SGD) Regressor** *(with target standardization via `TransformedTargetRegressor`)*
- **Decision Tree Regressor**
- **Random Forest Regressor**
- **Histogram-Based Gradient Boosting Regressor**
- **PyTorch Neural Network** *(feedforward architecture with ReLU hidden layers, trained via mini-batch gradient descent to power the Gradio inference apps)*

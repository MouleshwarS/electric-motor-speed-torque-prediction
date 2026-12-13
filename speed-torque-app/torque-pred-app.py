from pathlib import Path
import tempfile

import gradio as gr
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    root_mean_squared_error,
)
import torch
import torch.nn as nn

APP_DIR = Path(__file__).resolve().parent
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

pp_files = joblib.load(APP_DIR / "tp_preprocessing_files.joblib")
sc = pp_files["scaler"]
feature_names = pp_files["feature_names"]
feature_stats = pp_files["feature_stats"]


class MotorTorqueNN(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


model = MotorTorqueNN(input_dim=len(feature_names)).to(device)
model.load_state_dict(
    torch.load(
        APP_DIR / "torque_prediction_pytorch_nn.pth",
        map_location=device,
        weights_only=True,
    )
)
model.eval()


def predict_single(*inputs: float) -> float:
    x = np.array(inputs, dtype=np.float32).reshape(1, -1)
    x_scaled = sc.transform(x)
    x_tensor = torch.tensor(x_scaled, dtype=torch.float32, device=device)

    with torch.inference_mode():
        pred_torque = model(x_tensor).item()

    return round(pred_torque, 2)


def predict_batch(csv_file):
    if csv_file is None:
        return None, "Please upload a CSV file.", None

    csv_path = csv_file if isinstance(csv_file, str) else csv_file.name
    batch_df = pd.read_csv(csv_path)

    missing_cols = [c for c in feature_names if c not in batch_df.columns]
    if missing_cols:
        return None, f"Error: Missing columns {missing_cols}", None

    X_batch = batch_df[feature_names].to_numpy(dtype=np.float32)
    X_batch_scaled = sc.transform(X_batch)
    X_batch_tensor = torch.tensor(
        X_batch_scaled, dtype=torch.float32, device=device
    )

    with torch.inference_mode():
        preds = model(X_batch_tensor).cpu().numpy().flatten()

    batch_df["Predicted_Motor_Torque_Nm"] = np.round(preds, 4)
    output_csv_path = str(
        Path(tempfile.gettempdir()) / "torque_batch_predictions.csv"
    )
    batch_df.to_csv(output_csv_path, index=False)

    target_col = [
        c
        for c in batch_df.columns
        if "torque" in c.lower() and c != "Predicted_Motor_Torque_Nm"
    ]
    fig, ax = plt.subplots(figsize=(10, 4))

    if target_col:
        y_true = batch_df[target_col[0]].to_numpy(dtype=np.float64)
        rmse = root_mean_squared_error(y_true, preds)
        mse = mean_squared_error(y_true, preds)
        mae = mean_absolute_error(y_true, preds)
        r2 = r2_score(y_true, preds)
        summary = (
            f"**Evaluated {len(batch_df)} samples** | "
            f"**MSE:** {mse:.4f} | **RMSE:** {rmse:.4f} | "
            f"**MAE:** {mae:.4f} | **$R^2$:** {r2:.4f}"
        )
        ax.plot(y_true[:200], label="Actual Torque (Nm)", color="blue")
        ax.plot(
            preds[:200],
            label="Predicted Torque (Nm)",
            color="red",
            linestyle="--",
        )
        ax.set_title(
            "Actual vs. Predicted Motor Torque (First 200 Samples)",
            fontweight="bold",
        )
    else:
        summary = f"**Generated predictions for {len(batch_df)} samples.**"
        ax.plot(preds[:200], label="Predicted Torque (Nm)", color="red")
        ax.set_title(
            "Predicted Motor Torque Trace (First 200 Samples)", fontweight="bold"
        )

    ax.set_xlabel("Sample", fontweight="bold")
    ax.set_ylabel("Motor Torque (Nm)", fontweight="bold")
    ax.legend()
    ax.grid(True)
    plt.tight_layout()

    return output_csv_path, summary, fig


with gr.Blocks(title="Motor Torque Predictor") as demo:
    gr.Markdown("# Electric Motor Torque (Nm) Predictor")
    gr.Markdown(
        "Simulate motor torque from operating parameters or upload a telemetry CSV"
        " for batch evaluation."
    )

    with gr.Tab("Interactive Operating-Point Simulator"):
        with gr.Row():
            with gr.Column(scale=2):
                sliders = [
                    gr.Slider(
                        minimum=feature_stats[col]["min"],
                        maximum=feature_stats[col]["max"],
                        value=feature_stats[col]["median"],
                        label=col,
                    )
                    for col in feature_names
                ]
            with gr.Column(scale=1):
                predict_btn = gr.Button("Predict Torque", variant="primary")
                torque_output = gr.Number(
                    value=predict_single(
                        *(feature_stats[col]["median"] for col in feature_names)
                    ),
                    label="Predicted Motor Torque (Nm)",
                )

        predict_btn.click(fn=predict_single, inputs=sliders, outputs=torque_output)
        for slider in sliders:
            slider.change(fn=predict_single, inputs=sliders, outputs=torque_output)

    with gr.Tab("Batch CSV Telemetry Evaluator"):
        file_input = gr.File(label="Upload Telemetry CSV", file_types=[".csv"])
        batch_btn = gr.Button("Run Batch Inference", variant="primary")
        metrics_md = gr.Markdown()
        trace_plot = gr.Plot()
        download_csv = gr.File(label="Download Predictions CSV")

        batch_btn.click(
            fn=predict_batch,
            inputs=file_input,
            outputs=[download_csv, metrics_md, trace_plot],
        )

if __name__ == "__main__":
    demo.launch(pwa=True)
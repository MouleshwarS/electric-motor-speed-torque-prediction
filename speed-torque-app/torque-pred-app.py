from pathlib import Path
import tempfile

import gradio as gr
from gradio.themes import Base
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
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

# Optional dataset torque bounds if saved in preprocessing metadata; fallback to safe PMSM bounds
torque_stats = pp_files.get(
    "target_stats", {"min": -250.0, "median": 10.0, "max": 260.0}
)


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


def _infer_array(X_raw: np.ndarray) -> np.ndarray:
    X_scaled = sc.transform(X_raw.astype(np.float32))
    X_tensor = torch.tensor(X_scaled, dtype=torch.float32, device=device)
    with torch.inference_mode():
        return model(X_tensor).cpu().numpy().flatten()


def _build_derived_cards_html(vals: dict[str, float], pred_torque: float) -> str:
    cards: list[tuple[str, str]] = []

    speed_key = next((k for k in vals if "speed" in k.lower()), None)
    if speed_key is not None:
        omega = (2.0 * np.pi * vals[speed_key]) / 60.0
        p_mech = (pred_torque * omega) / 1000.0
        cards.append(("Mech. Shaft Power", f"{p_mech:.2f} kW"))
        cards.append(("Angular Velocity", f"{omega:.2f} rad/s"))

    if "u_d" in vals and "u_q" in vals:
        v_mag = float(np.hypot(vals["u_d"], vals["u_q"]))
        cards.append(("Voltage Magnitude |V|", f"{v_mag:.2f} V"))

    if "i_d" in vals and "i_q" in vals:
        i_mag = float(np.hypot(vals["i_d"], vals["i_q"]))
        cards.append(("Current Magnitude |I|", f"{i_mag:.2f} A"))
        if abs(i_mag) > 1e-6:
            torque_per_amp = pred_torque / i_mag
            cards.append(("Torque / Current", f"{torque_per_amp:.3f} Nm/A"))

    if all(k in vals for k in ("u_d", "u_q", "i_d", "i_q")):
        p_elec = 1.5 * (
            vals["u_d"] * vals["i_d"] + vals["u_q"] * vals["i_q"]
        ) / 1000.0
        cards.append(("Active Elec. Power", f"{p_elec:.2f} kW"))

    if "pm" in vals and "coolant" in vals:
        delta_t = vals["pm"] - vals["coolant"]
        cards.append(("Rotor–Coolant ΔT", f"{delta_t:.2f} °C"))

    if not cards:
        return ""

    card_items = "".join(
        f"""
        <div style="background: var(--background-fill-secondary); border: 1px solid var(--border-color-primary);
                    border-radius: 8px; padding: 10px 14px; text-align: center;">
            <div style="font-size: 0.78rem; color: var(--body-text-color-subdued); font-weight: 600;">{title}</div>
            <div style="font-size: 1.05rem; font-weight: 700; margin-top: 2px;">{val}</div>
        </div>
        """
        for title, val in cards
    )

    return f"""
    <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(145px, 1fr)); gap: 10px; margin-top: 8px;">
        {card_items}
    </div>
    """


def _plot_torque_gauge(pred_torque: float):
    t_min = min(torque_stats["min"], pred_torque - 20.0)
    t_max = max(torque_stats["max"], pred_torque + 20.0)
    t_med = torque_stats["median"]

    fig, ax = plt.subplots(figsize=(6.5, 1.9))
    ax.barh([0], [t_max - t_min], left=t_min, height=0.45, color="#e2e8f0", edgecolor="black", linewidth=0.6)
    ax.axvline(0.0, color="#94a3b8", linestyle=":", linewidth=1.0)
    ax.axvline(t_med, color="#475569", linestyle="--", linewidth=1.2, label=f"Dataset Median ({t_med:.1f} Nm)")
    ax.scatter([pred_torque], [0], color="#dc2626", s=130, zorder=5, edgecolor="black", linewidth=0.8, label=f"Predicted ({pred_torque:.2f} Nm)")

    ax.set_xlim(t_min, t_max)
    ax.set_yticks([])
    ax.set_xlabel("Motor Torque (Nm)", fontweight="bold")
    ax.set_title("Operating Envelope Gauge", fontweight="bold", fontsize=10)
    ax.xaxis.set_major_formatter(ticker.ScalarFormatter(useOffset=False))
    ax.ticklabel_format(style="plain", axis="x")
    ax.grid(True, axis="x", linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    plt.tight_layout()
    plt.close(fig)
    return fig


def predict_single(*inputs: float):
    x = np.array(inputs, dtype=np.float32).reshape(1, -1)
    pred_torque = round(float(_infer_array(x)[0]), 2)
    vals = dict(zip(feature_names, inputs))
    cards_html = _build_derived_cards_html(vals, pred_torque)
    gauge_fig = _plot_torque_gauge(pred_torque)
    return pred_torque, cards_html, gauge_fig


def sweep_parameter(sweep_col: str, *slider_values: float):
    col_idx = feature_names.index(sweep_col)
    c_min = feature_stats[sweep_col]["min"]
    c_max = feature_stats[sweep_col]["max"]
    curr_val = slider_values[col_idx]

    grid_vals = np.linspace(c_min, c_max, 150, dtype=np.float32)
    X_sweep = np.tile(np.array(slider_values, dtype=np.float32), (150, 1))
    X_sweep[:, col_idx] = grid_vals

    preds = _infer_array(X_sweep)
    curr_pred = float(_infer_array(np.array(slider_values, dtype=np.float32).reshape(1, -1))[0])

    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(grid_vals, preds, color="#2563eb", linewidth=2.2, label="Predicted Torque Curve")
    ax.axvline(curr_val, color="#64748b", linestyle="--", linewidth=1.2, label=f"Current {sweep_col} ({curr_val:.2f})")
    ax.scatter([curr_val], [curr_pred], color="#dc2626", s=85, zorder=5, edgecolor="black", linewidth=0.8, label=f"Operating Point ({curr_pred:.2f} Nm)")

    ax.set_title(f"Motor Torque Sensitivity Sweep across '{sweep_col}'", fontweight="bold")
    ax.set_xlabel(sweep_col, fontweight="bold")
    ax.set_ylabel("Predicted Motor Torque (Nm)", fontweight="bold")
    ax.xaxis.set_major_formatter(ticker.ScalarFormatter(useOffset=False))
    ax.yaxis.set_major_formatter(ticker.ScalarFormatter(useOffset=False))
    ax.ticklabel_format(style="plain", axis="both")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    plt.tight_layout()
    plt.close(fig)
    return fig


def predict_batch(csv_file):
    if csv_file is None:
        return None, "Please upload a CSV file.", None

    csv_path = csv_file if isinstance(csv_file, str) else csv_file.name
    batch_df = pd.read_csv(csv_path)

    missing_cols = [c for c in feature_names if c not in batch_df.columns]
    if missing_cols:
        return None, f"Error: Missing columns {missing_cols}", None

    X_batch = batch_df[feature_names].to_numpy(dtype=np.float32)
    preds = _infer_array(X_batch)

    batch_df["Predicted_Motor_Torque_Nm"] = np.round(preds, 4)
    output_csv_path = str(Path(tempfile.gettempdir()) / "torque_batch_predictions.csv")
    batch_df.to_csv(output_csv_path, index=False)

    target_col = [
        c
        for c in batch_df.columns
        if "torque" in c.lower() and c != "Predicted_Motor_Torque_Nm"
    ]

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

        fig = plt.figure(figsize=(11, 7))
        gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1.0])
        ax_trace = fig.add_subplot(gs[0, :])
        ax_parity = fig.add_subplot(gs[1, 0])
        ax_resid = fig.add_subplot(gs[1, 1])

        ax_trace.plot(y_true[:200], label="Actual Torque (Nm)", color="#2563eb", linewidth=1.6)
        ax_trace.plot(preds[:200], label="Predicted Torque (Nm)", color="#dc2626", linestyle="--", linewidth=1.6)
        ax_trace.set_title("Actual vs. Predicted Motor Torque (First 200 Samples)", fontweight="bold")
        ax_trace.set_xlabel("Sample", fontweight="bold")
        ax_trace.set_ylabel("Motor Torque (Nm)", fontweight="bold")
        ax_trace.legend()
        ax_trace.grid(True, alpha=0.5)

        lims = [min(y_true.min(), preds.min()), max(y_true.max(), preds.max())]
        ax_parity.scatter(y_true, preds, alpha=0.35, s=12, color="#2563eb")
        ax_parity.plot(lims, lims, color="#dc2626", linestyle="--", linewidth=1.4, label="Ideal Fit (y = x)")
        ax_parity.set_title("Parity Plot (Actual vs. Predicted)", fontweight="bold")
        ax_parity.set_xlabel("Actual Torque (Nm)", fontweight="bold")
        ax_parity.set_ylabel("Predicted Torque (Nm)", fontweight="bold")
        ax_parity.legend()
        ax_parity.grid(True, alpha=0.5)

        residuals = y_true - preds
        ax_resid.hist(residuals, bins=40, color="#475569", edgecolor="black", linewidth=0.5)
        ax_resid.axvline(0.0, color="#dc2626", linestyle="--", linewidth=1.4)
        ax_resid.set_title("Prediction Residual Distribution", fontweight="bold")
        ax_resid.set_xlabel("Residual (Actual − Predicted Nm)", fontweight="bold")
        ax_resid.set_ylabel("Count", fontweight="bold")
        ax_resid.grid(True, alpha=0.5)

        for ax in (ax_trace, ax_parity, ax_resid):
            ax.ticklabel_format(style="plain", axis="both")
    else:
        summary = f"**Generated predictions for {len(batch_df)} samples.**"
        fig, (ax_trace, ax_hist) = plt.subplots(2, 1, figsize=(10, 6.5))

        ax_trace.plot(preds[:200], label="Predicted Torque (Nm)", color="#dc2626", linewidth=1.6)
        ax_trace.set_title("Predicted Motor Torque Trace (First 200 Samples)", fontweight="bold")
        ax_trace.set_xlabel("Sample", fontweight="bold")
        ax_trace.set_ylabel("Motor Torque (Nm)", fontweight="bold")
        ax_trace.legend()
        ax_trace.grid(True, alpha=0.5)

        ax_hist.hist(preds, bins=40, color="#2563eb", edgecolor="black", linewidth=0.5)
        ax_hist.axvline(np.median(preds), color="#dc2626", linestyle="--", linewidth=1.4, label=f"Median ({np.median(preds):.2f} Nm)")
        ax_hist.set_title("Batch Predicted Torque Distribution", fontweight="bold")
        ax_hist.set_xlabel("Predicted Motor Torque (Nm)", fontweight="bold")
        ax_hist.set_ylabel("Sample Count", fontweight="bold")
        ax_hist.legend()
        ax_hist.grid(True, alpha=0.5)

        for ax in (ax_trace, ax_hist):
            ax.ticklabel_format(style="plain", axis="both")

    plt.tight_layout()
    plt.close(fig)
    return output_csv_path, summary, fig


init_vals = [feature_stats[col]["median"] for col in feature_names]
init_torque, init_cards, init_gauge = predict_single(*init_vals)

em_theme = Base(
    primary_hue="amber",
    secondary_hue="slate",
    neutral_hue="slate",
)

with gr.Blocks(title="Motor Torque Predictor") as demo:
    gr.Markdown("# Electric Motor Torque (Nm) Predictor")
    gr.Markdown(
        "Simulate motor torque from operating parameters, inspect parameter sensitivity sweeps, "
        "or upload a telemetry CSV for batch evaluation."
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
                    value=init_torque,
                    label="Predicted Motor Torque (Nm)",
                )
                gauge_plot = gr.Plot(value=init_gauge)
                derived_cards = gr.HTML(value=init_cards)

        predict_btn.click(
            fn=predict_single,
            inputs=sliders,
            outputs=[torque_output, derived_cards, gauge_plot],
        )

    with gr.Tab("Operating-Parameter Sensitivity Sweep"):
        gr.Markdown(
            "Sweep a single operating parameter across its full range while holding all other "
            "parameters at their current simulator slider values."
        )
        with gr.Row():
            sweep_dropdown = gr.Dropdown(
                choices=feature_names,
                value="i_q" if "i_q" in feature_names else feature_names[0],
                label="Parameter to Sweep",
            )
            sweep_btn = gr.Button("Run Parameter Sweep", variant="primary")

        sweep_plot = gr.Plot(
            value=sweep_parameter(
                "i_q" if "i_q" in feature_names else feature_names[0],
                *init_vals,
            )
        )

        sweep_btn.click(
            fn=sweep_parameter,
            inputs=[sweep_dropdown, *sliders],
            outputs=sweep_plot,
        )
        sweep_dropdown.change(
            fn=sweep_parameter,
            inputs=[sweep_dropdown, *sliders],
            outputs=sweep_plot,
        )

    # Register slider listeners after both tabs' outputs are defined
    for slider in sliders:
        slider.change(
            fn=predict_single,
            inputs=sliders,
            outputs=[torque_output, derived_cards, gauge_plot],
        )
        slider.change(
            fn=sweep_parameter,
            inputs=[sweep_dropdown, *sliders],
            outputs=sweep_plot,
        )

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
    demo.launch(theme=em_theme, 
                server_name="127.0.0.1",
                server_port=7860,
                inbrowser=True,
                pwa=True)

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
data_dir = os.path.join(base_dir, "01_data")
output = os.path.join(base_dir, "03_figure")
os.makedirs(output, exist_ok=True)

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman"]

crops = [
    ("Maize", "Maize_Total_LSTM_Test.csv", "a"),
    ("Wheat", "Wheat_Total_LSTM_Test.csv", "b"),
    ("Rice", "Rice_Total_LSTM_Test.csv", "c"),
    ("Soybean", "Soybean_Total_LSTM_Test.csv", "d"),
]

# Format: (point_estimate, ci_low, ci_high) -- replace 0.00 with precomputed values
stats_dict = {
    "Maize":   {"r2": (0.00, 0.88, 0.89), "roc": (0.00, 0.75, 0.77), "mape": (0.00, 15.98, 16.94)},
    "Wheat":   {"r2": (0.00, 0.90, 0.92), "roc": (0.00, 0.81, 0.83), "mape": (0.00, 12.42, 13.51)},
    "Rice":    {"r2": (0.00, 0.93, 0.95), "roc": (0.00, 0.78, 0.81), "mape": (0.00, 9.27, 10.27)},
    "Soybean": {"r2": (0.00, 0.69, 0.72), "roc": (0.00, 0.71, 0.73), "mape": (0.00, 13.52, 14.41)},
}

for crop, filename, panel in crops:
    data = pd.read_csv(os.path.join(data_dir, filename))

    s = stats_dict[crop]
    stats_text = (
        f"$R^2$ = {s['r2'][0]:.2f} [{s['r2'][1]:.2f}, {s['r2'][2]:.2f}]\n"
        f"ROC score = {s['roc'][0]:.2f} [{s['roc'][1]:.2f}, {s['roc'][2]:.2f}]\n"
        f"MAPE = {s['mape'][0]:.2f}% [{s['mape'][1]:.2f}, {s['mape'][2]:.2f}]"
    )

    fig, ax = plt.subplots(figsize=(3.8, 3.5), dpi=600)

    hexbin = ax.hexbin(
        data["records"], data["predicts"],
        gridsize=50, cmap="plasma", mincnt=1, alpha=0.8
    )
    cb = fig.colorbar(hexbin, ax=ax, pad=0.01, aspect=50, shrink=0.9)
    cb.ax.tick_params(labelsize=8)
    if crop == "Soybean":
        cb.set_label("Density", fontsize=9)

    ax.set_xlabel("Yield records (kg/ha)", fontsize=9)
    if crop == "Maize":
        ax.set_ylabel("Yield estimates (kg/ha)", fontsize=9)

    ax.tick_params(axis="both", labelsize=8, pad=3)
    ax.xaxis.set_label_coords(0.5, -0.12)
    if crop == "Maize":
        ax.yaxis.set_label_coords(-0.25, 0.5)

    if crop == "Maize":
        ax.yaxis.set_major_locator(MultipleLocator(5000))
    else:
        ax.yaxis.set_major_locator(MultipleLocator(2000))

    ax.text(
        0.98, 0.01, stats_text,
        transform=ax.transAxes, fontsize=8,
        ha="right", va="bottom"
    )

    lims = [
        min(ax.get_xlim()[0], ax.get_ylim()[0]),
        max(ax.get_xlim()[1], ax.get_ylim()[1])
    ]
    line1, = ax.plot(
        lims, lims, lw=1.5, color="black",
        alpha=0.7, linestyle="--", label="1:1 line"
    )

    fit_params = np.polyfit(data["records"], data["predicts"], 1)
    fit_line = np.polyval(fit_params, lims)
    line2, = ax.plot(
        lims, fit_line, color="red", lw=1.5, label="Fitted line"
    )

    ax.legend(
        handles=[line1, line2], loc="upper left",
        frameon=True, framealpha=0.8, fontsize=8, edgecolor="none"
    )
    ax.text(
        0.98, 0.98, panel, transform=ax.transAxes,
        ha="right", va="top", fontsize=10
    )
    ax.grid(True, linestyle="--", alpha=0.3)

    plt.tight_layout()
    plt.savefig(
        os.path.join(output, f"{crop}_density_scatter.svg"),
        format="svg", bbox_inches="tight"
    )
    plt.savefig(
        os.path.join(output, f"{crop}_density_scatter.tif"),
        format="tif", dpi=600, bbox_inches="tight"
    )
    plt.close(fig)

print("Fig. 2a-d finished.")

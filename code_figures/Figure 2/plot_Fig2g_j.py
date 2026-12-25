import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
data_dir = os.path.join(base_dir, "01_data")
output = os.path.join(base_dir, "03_figure")
os.makedirs(output, exist_ok=True)

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman"]

dfall_test = pd.read_csv(
    os.path.join(data_dir, "LSTM_Null_Model_Total.csv")
)
dfall_test["Number"] = (
    dfall_test["Number"].astype(str).str.strip().str.upper()
)

roman_order = [
    "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X",
    "XI", "XII", "XIII", "XIV", "XV", "XVI", "XVII", "XVIII", "XIX", "XX"
]
roman_to_int = {roman: i + 1 for i, roman in enumerate(roman_order)}

unknown_numbers = sorted(set(dfall_test["Number"].dropna()) - set(roman_order))
if unknown_numbers:
    raise ValueError(f"Unrecognized region labels: {unknown_numbers}")

crops = ["Maize", "Wheat", "Rice", "Soybean"]
panel_letters = {"Maize": "g", "Wheat": "h", "Rice": "i", "Soybean": "j"}
region_numbers = {"Maize": 14, "Wheat": 13, "Rice": 17, "Soybean": 6}

models = ["LSTM", "Null"]
colors = {"LSTM": "#c7543e", "Null": "#e7c4bd"}
scatter_colors = {"LSTM": "#ffa285", "Null": "#006383"}

for crop in crops:
    crop_data = dfall_test[dfall_test["crop"] == crop].copy()
    crop_data = crop_data[
        crop_data["data"].astype(str).str.lower() == "test"
    ].copy()
    crop_data["mape"] = pd.to_numeric(crop_data["mape"], errors="coerce") * 100

    present_numbers = [
        roman for roman in roman_order
        if roman in set(crop_data["Number"])
    ]
    if len(present_numbers) != region_numbers[crop]:
        raise ValueError(
            f"{crop}: expected {region_numbers[crop]} regions, "
            f"found {len(present_numbers)}."
        )

    x_position = {roman: i for i, roman in enumerate(present_numbers)}
    crop_data["x_pos"] = crop_data["Number"].map(x_position)
    crop_data = crop_data.sort_values("x_pos")

    fig, ax1 = plt.subplots(figsize=(5.6, 2.7))
    ax2 = ax1.twinx()

    for model in models:
        model_data = crop_data[crop_data["model"] == model].sort_values("x_pos")
        if model == "LSTM":
            ax2.bar(
                model_data["x_pos"], model_data["mape"],
                color=colors["LSTM"], width=0.4,
                alpha=0.5, zorder=2
            )
        else:
            ax2.bar(
                model_data["x_pos"], model_data["mape"],
                color=colors["Null"], width=0.8,
                alpha=0.5, zorder=1
            )

    for model in models:
        model_data = crop_data[crop_data["model"] == model].sort_values("x_pos")
        ax1.plot(
            model_data["x_pos"], model_data["ROC"],
            color=colors[model], linestyle="-",
            linewidth=2, zorder=4 if model == "LSTM" else 3
        )

    for model in models:
        model_data = crop_data[crop_data["model"] == model].sort_values("x_pos")
        if model == "LSTM":
            ax1.scatter(
                model_data["x_pos"], model_data["R2"],
                color=scatter_colors["LSTM"], marker="+",
                s=150, linewidths=2, alpha=1, zorder=6
            )
        else:
            ax1.scatter(
                model_data["x_pos"], model_data["R2"],
                color=scatter_colors["Null"], marker="o",
                edgecolors="white", s=70, alpha=1, zorder=5
            )

    tick_positions = np.arange(len(present_numbers))
    ax1.set_xticks(tick_positions)
    ax1.set_xticklabels(present_numbers)

    for roman, tick in zip(present_numbers, ax1.get_xticklabels()):
        if roman_to_int[roman] > 5:
            tick.set_rotation(45)
            tick.set_ha("right")
            tick.set_rotation_mode("anchor")

    ax1.set_xlim(-0.5, len(present_numbers) - 0.5)

    if crop in ["Maize", "Rice"]:
        ax1.set_ylabel("R² (ROC)", fontsize=12)
    ax1.set_ylim(0, 1.1)
    ax1.set_yticks(np.arange(0, 1.1, 0.2))

    if crop in ["Wheat", "Soybean"]:
        ax2.set_ylabel("MAPE(%)", fontsize=12)
    max_mape = crop_data["mape"].max()
    ax2.set_ylim(0, max_mape * 1.1 if pd.notna(max_mape) and max_mape > 0 else 1)

    ax1.text(
        0.98, 0.98, panel_letters[crop],
        transform=ax1.transAxes, ha="right", va="top", fontsize=10
    )
    ax1.grid(True, alpha=0.3)
    ax1.set_axisbelow(True)

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.24)

    fig.savefig(
        os.path.join(output, f"{crop}_LSTM_comparison.svg"),
        format="svg", dpi=600, bbox_inches="tight"
    )
    fig.savefig(
        os.path.join(output, f"{crop}_LSTM_comparison.tif"),
        format="tif", dpi=600, bbox_inches="tight"
    )
    plt.close(fig)


legend_handles = [
    Line2D([0], [0], marker="o", color="none",
           markerfacecolor=scatter_colors["Null"], markeredgecolor="white",
           markersize=7, label="Null R²"),
    Line2D([0], [0], marker="+", color=scatter_colors["LSTM"],
           linestyle="none", markersize=9, markeredgewidth=1.8,
           label="LSTM R²"),
    Line2D([0], [0], color=colors["Null"], linewidth=2,
           label="Null ROC score"),
    Line2D([0], [0], color=colors["LSTM"], linewidth=2,
           label="LSTM ROC score"),
    Patch(facecolor=colors["Null"], alpha=0.5, label="Null MAPE"),
    Patch(facecolor=colors["LSTM"], alpha=0.5, label="LSTM MAPE"),
]

fig = plt.figure(figsize=(9, 0.45))
fig.legend(
    handles=legend_handles, loc="center", ncol=6,
    frameon=False, fontsize=8, handlelength=1.5,
    columnspacing=1.2
)
fig.savefig(
    os.path.join(output, "Fig2g_j_legend.svg"),
    format="svg", bbox_inches="tight", transparent=True
)
plt.close(fig)

print("Fig. 2g-j finished.")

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

results_dfall = pd.read_csv(
    os.path.join(data_dir, "modelcomparison_test.csv")
)
dfall_test = results_dfall[
    results_dfall["data"].astype(str).str.lower() == "test"
]

models = ["LSTM", "CatBoost", "LightGBM", "XGBoost", "RF"]
crops = ["Maize", "Wheat", "Rice", "Soybean"]
x_pos = np.arange(len(models))
bar_width = 0.2
colors = plt.cm.tab10.colors

# Fig. 2e
fig, ax = plt.subplots(figsize=(4.5, 2.7))

for i, model in enumerate(models):
    for j, crop in enumerate(crops):
        sub = dfall_test[
            (dfall_test["model"] == model) &
            (dfall_test["Crop"] == crop)
        ]
        r2_values = sub["R2"]

        if not r2_values.empty:
            mean_r2 = r2_values.mean()
            std_error = r2_values.std() / np.sqrt(len(r2_values))
            xpos = i + j * bar_width - 1.5 * bar_width

            ax.bar(
                xpos, mean_r2, width=bar_width,
                color=colors[j], alpha=0.7, zorder=0
            )
            ax.errorbar(
                xpos, mean_r2, yerr=std_error,
                fmt=" ", color="black", ecolor="black",
                elinewidth=1.5, capsize=3, capthick=2,
                alpha=0.5, zorder=1
            )

        roc_values = sub["ROC"]
        if not roc_values.empty:
            xpos = i + j * bar_width - 1.5 * bar_width
            ax.scatter(
                np.full(len(roc_values), xpos), roc_values,
                alpha=1, s=5, color=colors[j], zorder=2
            )
            ax.scatter(
                xpos, roc_values.mean(), marker="+",
                color=colors[j], s=250, zorder=3
            )

ax.set_ylabel("R² (ROC)", fontsize=12)
ax.set_xticks(x_pos)
ax.set_xticklabels(models, rotation=0)
ax.text(0.98, 0.98, "e", transform=ax.transAxes,
        ha="right", va="top", fontsize=10)
ax.grid(alpha=0.3)

legend_e = [
    Patch(facecolor="white", edgecolor="black", label="R²"),
    Line2D([0], [0], marker="+", color="black", linestyle="none",
           markersize=8, label="ROC score"),
]
legend_e += [
    Patch(facecolor=colors[j], edgecolor="none", label=crop)
    for j, crop in enumerate(crops)
]
ax.legend(
    handles=legend_e, loc="upper center",
    bbox_to_anchor=(0.5, 1.23), ncol=6,
    frameon=False, fontsize=8, handlelength=1.1,
    columnspacing=0.8
)

plt.tight_layout()
fig.subplots_adjust(top=0.80)
fig.savefig(os.path.join(output, "modelcomparison_test.svg"),
            format="svg", bbox_inches="tight")
fig.savefig(os.path.join(output, "modelcomparison_test.tif"),
            format="tif", dpi=600, bbox_inches="tight")
plt.close(fig)


# Fig. 2f
fig, ax = plt.subplots(figsize=(4.5, 2.7))

for i, model in enumerate(models):
    for j, crop in enumerate(crops):
        mape_values = dfall_test[
            (dfall_test["model"] == model) &
            (dfall_test["Crop"] == crop)
        ]["mape"] * 100

        if not mape_values.empty:
            mean_mape = mape_values.mean()
            std_error = mape_values.std() / np.sqrt(len(mape_values))
            xpos = i + j * bar_width - 1.5 * bar_width

            ax.bar(
                xpos, mean_mape, width=bar_width,
                color=colors[j], alpha=0.7
            )
            ax.errorbar(
                xpos, mean_mape, yerr=std_error,
                fmt=" ", color="black", ecolor="black",
                elinewidth=1, capsize=3, capthick=2, alpha=0.5
            )

ax.set_ylabel("MAPE (%)", fontsize=12)
ax.set_xticks(x_pos)
ax.set_xticklabels(models, rotation=0)
ax.text(0.98, 0.98, "f", transform=ax.transAxes,
        ha="right", va="top", fontsize=10)
ax.grid(alpha=0.3)

legend_f = [
    Patch(facecolor=colors[j], edgecolor="none", label=crop)
    for j, crop in enumerate(crops)
]
ax.legend(
    handles=legend_f, loc="upper center",
    bbox_to_anchor=(0.5, 1.17), ncol=4,
    frameon=False, fontsize=8
)

plt.tight_layout()
fig.subplots_adjust(top=0.83)
fig.savefig(os.path.join(output, "modelcomparison_test_mape.svg"),
            format="svg", bbox_inches="tight")
fig.savefig(os.path.join(output, "modelcomparison_test_mape.tif"),
            format="tif", dpi=600, bbox_inches="tight")
plt.close(fig)

print("Fig. 2e-f finished.")

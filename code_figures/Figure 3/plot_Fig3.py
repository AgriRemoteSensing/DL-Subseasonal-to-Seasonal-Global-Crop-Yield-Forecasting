from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

BASE = Path(__file__).resolve().parents[2]
DATA_DIR = BASE / "01_data" / "01_table"
OUTPUT_DIR = BASE / "03_figure"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
STEM = "Figure3"

CROPS = ["01_Maize", "02_Wheat", "03_Rice", "04_Soybean"]
N_REGIONS = dict(zip(CROPS, [14, 13, 17, 6]))
ROMAN_ORDER = [
    "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX",
    "X", "XI", "XII", "XIII", "XIV", "XV", "XVI", "XVII",
]
METRICS = ["R2", "MAPE", "ROC"]

LABELS = {"R2": "R²", "MAPE": "MAPE", "ROC": "ROC score"}
LEGEND_VAL_LABELS = {
    "R2": "R² value",
    "MAPE": "MAPE value",
    "ROC": "ROC score",
}
LEGEND_CHG_LABELS = {
    "R2": "R² change",
    "MAPE": "MAPE change",
    "ROC": "ROC score change",
}
THRESHOLD_FRACTION = 0.80

BLUE = "#5f9cc8"
ORANGE = "#f2ad70"
SHADE = "#bcbddc"
RED_THRESH = "#df4b53"
BROWN_RIGHT = "#b37842"
ERR_BROWN = "#a3764f"


def threshold(s, metric):
    if metric == "MAPE":
        return s.max() - THRESHOLD_FRACTION * (s.max() - s.min())
    return s.min() + THRESHOLD_FRACTION * (s.max() - s.min())


g = pd.read_csv(DATA_DIR / "Global_index.csv")
ch = pd.read_csv(DATA_DIR / "Global_index_Change.csv")
op = pd.read_csv(DATA_DIR / "optimum_week_region_80.csv")

raw_mape = g.loc[g.Type == "S2S", "MAPE"]
MAPE_TO_PERCENT = raw_mape.max() <= 1.5

panels = []
for crop in CROPS:
    for m in METRICS:
        scale = 100.0 if (m == "MAPE" and MAPE_TO_PERCENT) else 1.0
        sub_g = g[(g.crop == crop) & (g.Type == "S2S")].copy()
        sub_g[m] = sub_g[m] * scale
        a = sub_g.groupby("forecastData")[m]
        b = ch[(ch.crop == crop) & (ch.Type == "S2S")].groupby("forecastData")[m]

        p = pd.DataFrame(dict(
            mean=a.mean(),
            sd=a.std(ddof=1),
            n=a.count(),
            increment=b.mean(),
            increment_sd=b.std(ddof=1),
            increment_n=b.count(),
        ))
        p["se"] = p.sd / np.sqrt(p.n)
        p["increment_se"] = p.increment_sd / np.sqrt(p.increment_n)
        p["threshold"] = threshold(p["mean"], m)
        p["week"] = p.index.str.split("_").str[-1].astype(int)
        p["crop"], p["metric"] = crop[3:], m
        panels.append(p.reset_index().sort_values("week"))

stats = pd.concat(panels, ignore_index=True)

heat = op[op.DataType == "S2S"].copy()
heat["crop"] = pd.Categorical(heat["crop"], categories=[c[3:] for c in CROPS], ordered=True)
heat["Number"] = pd.Categorical(
    heat["Number"].astype(str).str.strip(),
    categories=ROMAN_ORDER,
    ordered=True,
)
heat["index"] = heat["index"].replace({"Optimum Week": "Opt Week"})

matrix = heat.pivot_table(
    index="index",
    columns=["crop", "Number"],
    values="week",
    aggfunc="first",
    observed=True,
)
expected_cols = pd.MultiIndex.from_tuples(
    [(c[3:], ROMAN_ORDER[i]) for c in CROPS for i in range(N_REGIONS[c])],
    names=["crop", "Number"],
)
matrix = matrix.reindex(index=["R²", "MAPE", "ROC", "Opt Week"], columns=expected_cols)

LAYOUT = {
    "figsize": (14.5, 11.2),
    "grid_left": 0.065,
    "grid_right": 0.935,
    "grid_top": 0.955,
    "grid_bottom": 0.330,
    "wspace": 0.34,
    "hspace": 0.16,
    "show_left_ylabel_all_cols": False,
    "show_right_ylabel_all_cols": False,
    "show_xlabel_all_rows": False,
    "show_xticklabels_all_rows": False,
    "mape_label": "MAPE (%)",
    "hm_bottom": 0.095,
    "hm_height": 0.175,
    "hm_crop_title_y": -0.14,
    "hm_panel_label_pos": (-0.032, 1.04),
    "cax_rect": [0.24, 0.035, 0.52, 0.015],
    "font_family": "Times New Roman",
    "base_fontsize": 10.5,
    "axis_labelsize": 11,
    "right_ylabelsize": 10.5,
    "title_size": 12.5,
    "xtick_size": 9.5,
    "ytick_size": 9.5,
    "panel_label_size": 11.5,
    "legend_size": 8.5,
    "hm_xtick_size": 8.5,
    "hm_ytick_size": 10,
    "hm_crop_title_size": 11.5,
    "axes_linewidth": 0.7,
    "line_width": 1.2,
    "marker_size": 3.8,
    "thresh_linewidth": 0.95,
    "bar_width": 0.72,
    "bar_alpha": 0.70,
    "shade_alpha": 0.28,
    "err_capsize": 2.4,
    "err_lw": 0.65,
    "left_y_nbins": 5,
    "right_y_nbins": 5,
    "xlabel_pad": 3,
    "left_ylabel_pad": 4,
    "right_ylabel_pad": 4,
    "title_pad": 8,
    "legend_locs": {0: "upper left", 1: "lower left", 2: "lower right"},
    "legend_ncol": 1,
}


def build_figure3(stats, matrix, cfg):
    plt.rcParams.update({
        "font.family": cfg["font_family"],
        "font.size": cfg["base_fontsize"],
        "axes.labelsize": cfg["axis_labelsize"],
        "axes.titlesize": cfg["title_size"],
        "xtick.labelsize": cfg["xtick_size"],
        "ytick.labelsize": cfg["ytick_size"],
        "axes.linewidth": cfg["axes_linewidth"],
        "lines.linewidth": cfg["line_width"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })

    fig = plt.figure(figsize=cfg["figsize"])
    grid = fig.add_gridspec(
        3, 4,
        left=cfg["grid_left"],
        right=cfg["grid_right"],
        bottom=cfg["grid_bottom"],
        top=cfg["grid_top"],
        wspace=cfg["wspace"],
        hspace=cfg["hspace"],
    )

    for ci, crop in enumerate(CROPS):
        for ri, m in enumerate(METRICS):
            p = stats[(stats.crop == crop[3:]) & (stats.metric == m)].sort_values("week")
            ax = fig.add_subplot(grid[ri, ci])
            twin = ax.twinx()

            ax.plot(
                p.week, p["mean"], color=BLUE, marker="o",
                markersize=cfg["marker_size"], label=LEGEND_VAL_LABELS[m], zorder=4,
            )
            ax.fill_between(
                p.week.to_numpy(),
                (p["mean"] - p.se).to_numpy(),
                (p["mean"] + p.se).to_numpy(),
                color=SHADE, alpha=cfg["shade_alpha"], zorder=1,
            )
            ax.axhline(
                p.threshold.iloc[0], color=RED_THRESH, linestyle="--",
                linewidth=cfg["thresh_linewidth"], label="80% threshold", zorder=5,
            )

            q = p[p.increment.notna()]
            lower = np.where(q.increment < 0, q.increment_se, 0)
            upper = np.where(q.increment >= 0, q.increment_se, 0)
            twin.bar(
                q.week, q.increment, width=cfg["bar_width"], color=ORANGE,
                alpha=cfg["bar_alpha"], zorder=2,
                yerr=np.vstack([lower, upper]), capsize=cfg["err_capsize"],
                error_kw=dict(ecolor=ERR_BROWN, elinewidth=cfg["err_lw"], capthick=cfg["err_lw"]),
                label=LEGEND_CHG_LABELS[m],
            )

            twin.set_zorder(0)
            ax.set_zorder(1)
            ax.patch.set_visible(False)

            ax.set_xlim(12.6, 0.4)
            ax.set_xticks(range(12, 0, -1))
            if cfg["show_xlabel_all_rows"] or ri == 2:
                ax.set_xlabel("Lead week", labelpad=cfg["xlabel_pad"])
            if not (cfg["show_xticklabels_all_rows"] or ri == 2):
                ax.tick_params(axis="x", labelbottom=False)

            if cfg["show_left_ylabel_all_cols"] or ci == 0:
                ylabel_text = cfg["mape_label"] if m == "MAPE" else LABELS[m]
                ax.set_ylabel(ylabel_text, color=BLUE, labelpad=cfg["left_ylabel_pad"])

            if cfg["show_right_ylabel_all_cols"] or ci == 3:
                twin.set_ylabel(
                    "Relative skill change (%)", color=BROWN_RIGHT,
                    fontsize=cfg["right_ylabelsize"], labelpad=cfg["right_ylabel_pad"],
                )

            ax.tick_params(axis="y", labelcolor=BLUE, width=0.6, length=3, pad=2)
            twin.tick_params(axis="y", labelcolor=BROWN_RIGHT, width=0.6, length=3, pad=2)
            ax.tick_params(axis="x", width=0.6, length=3, pad=2)
            ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(cfg["left_y_nbins"]))
            twin.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(cfg["right_y_nbins"]))

            ax.text(
                0.985, 0.97, chr(ord("a") + ci * 3 + ri), transform=ax.transAxes,
                ha="right", va="top", fontweight="bold", fontsize=cfg["panel_label_size"], zorder=10,
            )

            if ri == 0:
                ax.set_title(crop[3:], pad=cfg["title_pad"])

            if ci == 0:
                handles = [
                    Line2D([0], [0], color=BLUE, marker="o", markersize=3.2, lw=1.0, label=LEGEND_VAL_LABELS[m]),
                    Line2D([0], [0], color=RED_THRESH, linestyle="--", lw=0.95, label="80% threshold"),
                    Patch(facecolor=ORANGE, alpha=cfg["bar_alpha"], label=LEGEND_CHG_LABELS[m]),
                ]
                ax.legend(
                    handles=handles,
                    loc=cfg["legend_locs"][ri],
                    ncol=cfg["legend_ncol"],
                    fontsize=cfg["legend_size"],
                    frameon=False,
                    borderaxespad=0.35,
                    handlelength=1.5,
                    labelspacing=0.18,
                )

    hm_left = cfg["grid_left"]
    hm_width = cfg["grid_right"] - cfg["grid_left"]
    hm = fig.add_axes([hm_left, cfg["hm_bottom"], hm_width, cfg["hm_height"]])

    rgba = plt.cm.Spectral(np.linspace(0, 1, 256))
    rgba[:, 3] = 0.8
    cmap = ListedColormap(rgba)
    mesh = hm.pcolormesh(
        np.arange(51), np.arange(5), matrix.to_numpy(),
        cmap=cmap, vmin=1, vmax=12,
        edgecolors="white", linewidth=0.35, rasterized=False,
    )
    hm.set_ylim(4, 0)
    hm.set_xlim(0, 50)
    hm.set_yticks(
        np.arange(4) + 0.5,
        ["R²", "MAPE", "ROC score", "Opt Week"],
        fontsize=cfg["hm_ytick_size"],
    )
    hm.set_xticks(
        np.arange(50) + 0.5, [x[1] for x in matrix.columns],
        rotation=45, ha="right", rotation_mode="anchor", fontsize=cfg["hm_xtick_size"],
    )
    hm.tick_params(length=0, pad=4)
    for spine in hm.spines.values():
        spine.set_visible(False)

    mx, my = cfg["hm_panel_label_pos"]
    hm.text(mx, my, "m", transform=hm.transAxes, fontsize=cfg["panel_label_size"], fontweight="bold")

    begin = 0
    for crop in CROPS:
        n = N_REGIONS[crop]
        hm.text(
            begin + n / 2, cfg["hm_crop_title_y"], crop[3:],
            ha="center", va="bottom", fontsize=cfg["hm_crop_title_size"],
        )
        if begin:
            hm.axvline(begin, color="white", lw=1.2)
        begin += n

    cax = fig.add_axes(cfg["cax_rect"])
    opaque_cmap = ListedColormap(0.8 * rgba[:, :3] + 0.2)
    colorbar_map = matplotlib.cm.ScalarMappable(norm=mesh.norm, cmap=opaque_cmap)

    cb = fig.colorbar(
        colorbar_map,
        cax=cax,
        orientation="horizontal",
        ticks=np.arange(1, 13),
    )
    cb.ax.invert_xaxis()
    cb.solids.set_edgecolor("face")
    cb.set_label("Optimal forecast lead time (weeks)", labelpad=2)
    cb.ax.tick_params(length=2, width=0.5)
    cb.outline.set_linewidth(0.5)
    cb.solids.set_rasterized(False)

    return fig


fig = build_figure3(stats, matrix, LAYOUT)
fig.savefig(OUTPUT_DIR / f"{STEM}.svg", format="svg", bbox_inches="tight")
fig.savefig(OUTPUT_DIR / f"{STEM}.pdf", format="pdf", bbox_inches="tight")
fig.savefig(
    OUTPUT_DIR / f"{STEM}.tif",
    format="tif",
    dpi=600,
    bbox_inches="tight",
    pil_kwargs={"compression": "tiff_lzw"},
)
plt.close(fig)

print("Fig. 3 finished.")

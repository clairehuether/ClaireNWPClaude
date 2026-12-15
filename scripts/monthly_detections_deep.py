"""
Monthly mean detections per day for deep stations (≥500 m), peak_signal > 190.
Uses area-adjusted counts (raw × scaling_factor) normalised by recording days.
Covers full deployment: May 2018 – Jul 2019.
"""

import pathlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.colors as mcolors
from scipy import stats

DATA_DIR     = pathlib.Path("/home/jovyan/repos/ClaireNWP/data/ClaireNWP")
SCALING_FILE = pathlib.Path("/home/jovyan/repos/ClaireNWP/data/Scaling_Info/scaling_factors.csv")
QC_FILE      = pathlib.Path("/home/jovyan/repos/ClaireNWP/data/ClaireNWP/station_qc.csv")
OUT_DIR      = pathlib.Path("/home/jovyan/repos/ClaireNWP/outputs/figures")

PEAK_THRESHOLD = 190
DEPTH_MIN_M    = 500.0


meta_df = (pd.read_csv(SCALING_FILE)
           .rename(columns={"station": "station_code", "latitude": "lat",
                             "longitude": "lon", "water_depth_m": "depth_m"})
           [["station_code", "lat", "lon", "depth_m", "scaling_factor"]])
meta_df = meta_df[meta_df["depth_m"] >= DEPTH_MIN_M].reset_index(drop=True)
_reliable = set(pd.read_csv(QC_FILE).loc[lambda x: x["reliable"], "station"])
meta_df = meta_df[meta_df["station_code"].isin(_reliable)].reset_index(drop=True)

print("Loading data...")
all_data = pd.read_csv(DATA_DIR / "all_NWPdets.csv",
                     usecols=["station_code", "peak_signal", "start_time"])
filtered = all_data[
    (all_data["peak_signal"] > PEAK_THRESHOLD) &
    (all_data["station_code"].isin(set(meta_df["station_code"])))
].copy()
filtered["dt"]        = pd.to_datetime(filtered["start_time"], utc=True)
filtered["date"]      = filtered["dt"].dt.normalize()
filtered["yearmonth"] = filtered["dt"].dt.to_period("M")

# Area-adj per station per recording day
daily_det = (filtered.groupby(["station_code", "date"])
             .size().reset_index(name="detections"))
daily_det = daily_det.merge(meta_df[["station_code", "scaling_factor"]], on="station_code")
daily_det["det_adj"]   = daily_det["detections"] * daily_det["scaling_factor"]
daily_det["yearmonth"] = daily_det["date"].dt.to_period("M")

# Daily total area-adj across all active stations → monthly mean detections/day
daily_totals = daily_det.groupby("date")["det_adj"].sum().reset_index()
daily_totals["yearmonth"] = daily_totals["date"].dt.to_period("M")

all_yearmonths = sorted(daily_totals["yearmonth"].unique())
month_names    = [pd.Period(ym).to_timestamp().strftime("%b '%y")
                  for ym in all_yearmonths]
n_months = len(all_yearmonths)
monthly_means = daily_totals.groupby("yearmonth")["det_adj"].mean().reindex(all_yearmonths)

# Per-station per-month daily rate (boxplot groups)
station_monthly = (daily_det.groupby(["station_code", "yearmonth"])
                   .agg(total_adj=("det_adj", "sum"), n_days=("date", "nunique"))
                   .reset_index())
station_monthly["det_per_day"] = station_monthly["total_adj"] / station_monthly["n_days"]

groups   = [station_monthly.loc[station_monthly["yearmonth"] == ym, "det_per_day"].values
            for ym in all_yearmonths]
h_stat, kw_p = stats.kruskal(*groups)

# ── Shared colormap (matches heatmap_lon_month.py) ───────────────────────────
viridis_light = mcolors.LinearSegmentedColormap.from_list(
    "viridis_light", plt.cm.viridis(np.linspace(0.15, 0.95, 256))
)
PURPLE = viridis_light(0.1)  # deep purple from the low end of the colormap

# ── Figure: two panels ────────────────────────────────────────────────────────
fig, (ax_bar, ax_box) = plt.subplots(
    1, 2, figsize=(22, 7), facecolor="white",
    gridspec_kw={"wspace": 0.38}
)

# ── Left: bar chart (mean detections per day per month) ───────────────────────
ax_bar.bar(range(n_months), monthly_means.values,
           color=PURPLE, edgecolor="white", linewidth=0.6)
ax_bar.set_xticks(range(n_months))
ax_bar.set_xticklabels(month_names, fontsize=14, rotation=45, ha="right")
ax_bar.set_ylabel("Mean area-adjusted detections per recording day", fontsize=18)
ax_bar.set_title(
    "Mean Daily Detections by Month\n"
    f"Deep stations ≥500 m  |  peak_signal > {PEAK_THRESHOLD}  |  n = {meta_df.shape[0]} stations",
    fontsize=20, fontweight="bold"
)
ax_bar.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
ax_bar.spines[["top", "right"]].set_visible(False)
ax_bar.tick_params(axis="both", labelsize=10)

p_text = f"p = {kw_p:.4f}" if kw_p >= 0.0001 else "p < 0.0001"
ax_bar.text(0.98, 0.97,
            f"Kruskal-Wallis H = {h_stat:.2f}\n{p_text}",
            transform=ax_bar.transAxes, fontsize=16, va="top", ha="right",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                      edgecolor="0.6", alpha=0.9))

# ── Right: boxplot — per-station detections each month ───────────────────────
bp = ax_box.boxplot(
    groups,
    tick_labels=month_names,
    patch_artist=True,
    medianprops=dict(color="black", linewidth=2),
    boxprops=dict(linewidth=1.2),
    whiskerprops=dict(linewidth=1.2),
    capprops=dict(linewidth=1.2),
    flierprops=dict(marker="o", markersize=4, alpha=0.5, markeredgewidth=0),
)
for patch, flier in zip(bp["boxes"], bp["fliers"]):
    patch.set_facecolor(PURPLE)
    flier.set_markerfacecolor(PURPLE)

ax_box.set_ylabel("Area-adjusted detections per recording day", fontsize=18)
ax_box.set_title(
    "Per-Station Daily Detections by Month\n(box = middle 50% of stations, line = median)",
    fontsize=20, fontweight="bold"
)
ax_box.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.1f}"))
ax_box.spines[["top", "right"]].set_visible(False)
ax_box.tick_params(axis="x", labelsize=14, rotation=45)
ax_box.tick_params(axis="y", labelsize=10)

out = OUT_DIR / "nwp_monthly_detections_deep.png"
fig.savefig(out, dpi=300, bbox_inches="tight")
print(f"Figure saved → {out}")
plt.close(fig)

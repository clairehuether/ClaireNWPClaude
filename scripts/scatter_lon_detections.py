"""
Scatter plot: longitude vs. area-adjusted detections per station.
"""

import pathlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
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
all_data["month"] = pd.to_datetime(all_data["start_time"], utc=True).dt.month
filtered = all_data[
    (all_data["peak_signal"] > PEAK_THRESHOLD) &
    (all_data["station_code"].isin(set(meta_df["station_code"])))
]

# Per-station per-month counts — include all 51 stations (zeros for no detections)
month_order = [8, 9, 10, 11, 12, 1, 2, 3, 4]
month_names = ["Aug","Sep","Oct","Nov","Dec","Jan","Feb","Mar","Apr"]

det_monthly = filtered.groupby(["station_code", "month"]).size().reset_index(name="detections")
meta_51 = meta_df.copy()
grid = pd.MultiIndex.from_product(
    [meta_51["station_code"], month_order], names=["station_code", "month"]
).to_frame(index=False)
df = grid.merge(det_monthly, on=["station_code", "month"], how="left")
df["detections"] = df["detections"].fillna(0).astype(int)
df = df.merge(meta_df, on="station_code", how="left")
df["detections_adj"] = df["detections"] * df["scaling_factor"]

# ── Figure: 11 panels, one per month ─────────────────────────────────────────
fig, axes = plt.subplots(3, 3, figsize=(14, 12), facecolor="white")
fig.suptitle("Area-Adjusted Detections vs. Longitude by Month — Gulf of Alaska 2018",
             fontsize=22, fontweight="bold", y=0.98)

# Shared y-axis range across all panels
ymax = df["detections_adj"].max() * 1.05

for ax, month, name in zip(axes.flat, month_order, month_names):
    sub = df[df["month"] == month]
    ax.scatter(sub["lon"], sub["detections_adj"],
               color="#2196F3", s=40, alpha=0.8,
               edgecolors="white", linewidths=0.4, zorder=3)

    r, p = stats.pearsonr(sub["lon"], sub["detections_adj"])
    p_text = f"p = {p:.3f}" if p >= 0.001 else "p < 0.001"
    sig = " *" if p < 0.05 else ""
    ax.text(0.97, 0.97, f"r = {r:.2f}\n{p_text}{sig}",
            transform=ax.transAxes, fontsize=15, va="top", ha="right",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                      edgecolor="0.7", alpha=0.85))

    ax.set_title(name, fontsize=18, fontweight="bold")
    ax.set_xlim(-162, -148)
    ax.set_ylim(0, ymax)
    ax.invert_xaxis()
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)


fig.text(0.5, 0.02, "Longitude  (more western →)", ha="center", fontsize=18)
fig.text(0.02, 0.5, "Area-adjusted detections per station", va="center",
         rotation="vertical", fontsize=18)

fig.tight_layout(rect=[0.04, 0.04, 1, 0.96])
out = OUT_DIR / "nwp_scatter_lon_detections.png"
fig.savefig(out, dpi=300, bbox_inches="tight")
print(f"Figure saved → {out}")
plt.close(fig)

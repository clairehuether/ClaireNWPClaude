"""
Two separate figures:
  1. nwp_station_map.png      — station locations map
  2. nwp_heatmap_lon_month.png — heatmap of mean area-adjusted detections per day
                                  by longitude band × month (full deployment May 2018 – Jul 2019)
"""

import pathlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.colors as mcolors
import cartopy.crs as ccrs
import cartopy.feature as cfeature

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

# Area-adj per station per recording day
daily_det = (filtered.groupby(["station_code", "date"])
             .size().reset_index(name="detections"))
daily_det = daily_det.merge(meta_df[["station_code", "scaling_factor"]], on="station_code")
daily_det["det_adj"]   = daily_det["detections"] * daily_det["scaling_factor"]
daily_det["yearmonth"] = daily_det["date"].dt.to_period("M")

# Per-station per-month daily rate
station_monthly = (daily_det.groupby(["station_code", "yearmonth"])
                   .agg(total_adj=("det_adj", "sum"), n_days=("date", "nunique"))
                   .reset_index())
station_monthly["det_per_day"] = station_monthly["total_adj"] / station_monthly["n_days"]

all_yearmonths = sorted(station_monthly["yearmonth"].unique())
month_names    = [pd.Period(ym).to_timestamp().strftime("%b '%y")
                  for ym in all_yearmonths]

# ── Longitude band setup ──────────────────────────────────────────────────────
lon_edges  = np.arange(-162, -146, 2)
lon_labels = [f"{abs(e):.0f}–{abs(e+2):.0f}°W" for e in lon_edges[:-1]]
station_monthly = station_monthly.merge(meta_df[["station_code", "lon"]], on="station_code")
station_monthly["lon_bin"] = pd.cut(station_monthly["lon"], bins=lon_edges,
                                     labels=lon_labels, right=False)
meta_df["lon_bin"] = pd.cut(meta_df["lon"], bins=lon_edges, labels=lon_labels, right=False)

# Pivot: lon_bin × yearmonth, mean per-station daily rate across stations in band
pivot = (station_monthly.groupby(["lon_bin", "yearmonth"])["det_per_day"]
         .mean()
         .unstack("yearmonth")
         .reindex(columns=all_yearmonths)
         .reindex(lon_labels))

n_stations = (meta_df.assign(lon_bin=pd.cut(meta_df["lon"], bins=lon_edges,
                                              labels=lon_labels, right=False))
              .groupby("lon_bin")["station_code"].count()
              .reindex(lon_labels))

# ── Figure 1: Station map ─────────────────────────────────────────────────────
proj = ccrs.LambertConformal(central_longitude=-155, central_latitude=54,
                              standard_parallels=(50, 58))
fig_map, ax_map = plt.subplots(figsize=(12, 7), facecolor="white",
                                subplot_kw={"projection": proj})
ax_map.set_extent([-167, -146, 50, 60], crs=ccrs.PlateCarree())

ax_map.add_feature(cfeature.LAND,      facecolor="#d9cfc0", zorder=1)
ax_map.add_feature(cfeature.OCEAN,     facecolor="#cce5f0", zorder=0)
ax_map.add_feature(cfeature.COASTLINE, linewidth=0.7, edgecolor="0.3", zorder=2)
ax_map.add_feature(cfeature.BORDERS,   linewidth=0.5, edgecolor="0.5", zorder=2)

gl = ax_map.gridlines(
    draw_labels={"bottom": "x", "left": "y"},
    x_inline=False, y_inline=False,
    linewidth=0.5, color="gray", alpha=0.6,
    xlocs=range(-170, -140, 2), ylocs=range(48, 62, 2),
    crs=ccrs.PlateCarree(),
)
gl.xlabel_style = {"size": 11, "color": "black", "fontweight": "bold"}
gl.ylabel_style = {"size": 11, "color": "black", "fontweight": "bold"}

for edge in lon_edges[1:-1]:
    ax_map.plot([edge, edge], [48, 62], color="0.4", linewidth=0.8,
                linestyle="--", alpha=0.6, transform=ccrs.PlateCarree(), zorder=3)

ax_map.scatter(meta_df["lon"], meta_df["lat"], color="#39568c", s=70,
               edgecolors="white", linewidths=0.6, zorder=4,
               transform=ccrs.PlateCarree())
ax_map.set_title("Gulf of Alaska OBS Station Locations\n(deep stations ≥500 m)",
                 fontsize=22, fontweight="bold", pad=10)

out_map = OUT_DIR / "nwp_station_map.png"
fig_map.savefig(out_map, dpi=300, bbox_inches="tight")
print(f"Map saved → {out_map}")
plt.close(fig_map)

# ── Figure 2: Heatmap ─────────────────────────────────────────────────────────
viridis_light = mcolors.LinearSegmentedColormap.from_list(
    "viridis_light", plt.cm.viridis(np.linspace(0.15, 0.95, 256))
)
_valid = pivot.values[~np.isnan(pivot.values) & (pivot.values > 0)]
linear_norm = mcolors.LogNorm(vmin=max(0.1, _valid.min()), vmax=_valid.max())

fig_hm, (ax, ax_cb) = plt.subplots(
    1, 2, figsize=(14, 9), facecolor="white",
    gridspec_kw={"width_ratios": [20, 1], "wspace": 0.05}
)
fig_hm.suptitle(
    "Mean Area-Adjusted Detections per Station per Day by Longitude Band and Month\n"
    "Gulf of Alaska 2018–2019",
    fontsize=20, fontweight="bold", y=0.99
)

im = ax.imshow(pivot.values.T, aspect="auto", origin="upper",
               cmap=viridis_light, norm=linear_norm, interpolation="nearest")

for i, ym in enumerate(all_yearmonths):
    for j, lon_bin in enumerate(lon_labels):
        val = pivot.loc[lon_bin, ym]
        if not np.isnan(val) and val > 0:
            rgba = viridis_light(linear_norm(val))
            lum  = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            txt_color = "black" if lum > 0.45 else "white"
            ax.text(j, i, f"{val:.0f}", ha="center", va="center",
                    fontsize=11, fontweight="bold", color=txt_color)

ax.set_xticks(range(len(lon_labels)))
ax.set_xticklabels(lon_labels, fontsize=14)
ax.set_yticks(range(len(month_names)))
ax.set_yticklabels(month_names, fontsize=14)

ax2 = ax.twiny()
ax2.set_xlim(ax.get_xlim())
ax2.set_xticks(range(len(lon_labels)))
ax2.set_xticklabels(
    [f"{int(n_stations[b])} stations" if not np.isnan(n_stations[b]) else "0 stations"
     for b in lon_labels],
    fontsize=15, color="0.5"
)
ax2.xaxis.set_ticks_position("bottom")
ax2.xaxis.set_label_position("bottom")
ax2.spines["bottom"].set_position(("outward", 30))

ax.set_xlabel("Longitude band  (← more western)", fontsize=18, labelpad=42)
ax.set_ylabel("Month", fontsize=18)

cbar = fig_hm.colorbar(im, cax=ax_cb, cmap=viridis_light)
cbar.set_label("Mean area-adjusted\ndetections per recording day", fontsize=14, labelpad=8)
cbar.ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.0f}"))

fig_hm.subplots_adjust(top=0.92)
out_hm = OUT_DIR / "nwp_heatmap_lon_month.png"
fig_hm.savefig(out_hm, dpi=300, bbox_inches="tight")
print(f"Heatmap saved → {out_hm}")
plt.close(fig_hm)

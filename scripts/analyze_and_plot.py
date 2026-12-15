"""
NWP Alaska whale call detection analysis.
Filters: peak_signal > 190, station depth >= 500 ft (152.4 m).
Region: westernmost stations accounting for 25% of detections = Western GOA.
Normalizes by detection probability when file is provided.
Produces a poster figure: map + monthly histogram + regional boxplot.
"""

import pathlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.ticker as mticker
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from scipy import stats

# ── Paths ───────────────────────────────────────────────────────────────────
DATA_DIR = pathlib.Path("/home/jovyan/repos/ClaireNWP/data/ClaireNWP")
OUT_DIR  = pathlib.Path("/home/jovyan/repos/ClaireNWP/outputs/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SCALING_FILE = pathlib.Path("/home/jovyan/repos/ClaireNWP/data/Scaling_Info/scaling_factors.csv")
QC_FILE      = pathlib.Path("/home/jovyan/repos/ClaireNWP/data/ClaireNWP/station_qc.csv")

PEAK_THRESHOLD = 190
DEPTH_THRESHOLD_M = 500.0  # 500 m (matches scaling file coverage)

# ── Station metadata: lat, lon, depth_m (from IRIS FDSN XO 2018) ────────────
# depth_m is positive downward; stations shallower than DEPTH_THRESHOLD_M excluded.

meta_df = (pd.read_csv(SCALING_FILE)
           .rename(columns={"station": "station_code", "latitude": "lat",
                             "longitude": "lon", "water_depth_m": "depth_m"})
           [["station_code", "lat", "lon", "depth_m", "scaling_factor"]])
meta_df = meta_df[meta_df["depth_m"] >= DEPTH_THRESHOLD_M].reset_index(drop=True)
_reliable = set(pd.read_csv(QC_FILE).loc[lambda x: x["reliable"], "station"])
meta_df = meta_df[meta_df["station_code"].isin(_reliable)].reset_index(drop=True)

# ── Load and filter detections ───────────────────────────────────────────────
print("Loading data...")
all_data = pd.read_csv(DATA_DIR / "all_NWPdets.csv",
                       usecols=["station_code", "peak_signal", "start_time"])

# Keep only valid stations (passed depth filter) and signal threshold
valid_stations = set(meta_df["station_code"])
filtered = all_data[
    (all_data["peak_signal"] > PEAK_THRESHOLD) &
    (all_data["station_code"].isin(valid_stations))
].copy()

filtered["dt"]        = pd.to_datetime(filtered["start_time"], utc=True)
filtered["date"]      = filtered["dt"].dt.normalize()
filtered["yearmonth"] = filtered["dt"].dt.to_period("M")

print(f"Total detections after filters: {len(filtered):,}")

# ── Per-station detection counts ─────────────────────────────────────────────
detections = (
    filtered.groupby("station_code")
    .size()
    .reset_index(name="detections")
)

# Include stations with detections plus the 3 that recorded but detected nothing
stations = meta_df.merge(detections, on="station_code", how="left")
stations["detections"] = stations["detections"].fillna(0).astype(int)
# ── Apply area-based scaling (adjusted_count = raw_count × scaling_factor) ───
stations["detections_adj"] = stations["detections"] * stations["scaling_factor"]
count_col   = "detections_adj"
count_label = "Area-adjusted detections (× scaling factor)"

print(f"Stations after all filters: {len(stations)}")

# ── Detection-weighted western boundary (25% of detections) ──────────────────
stations_sorted = stations.sort_values("lon")
total = stations_sorted[count_col].sum()
stations_sorted["cum_frac"] = stations_sorted[count_col].cumsum() / total
lon_cutoff = stations_sorted.loc[stations_sorted["cum_frac"] <= 0.25, "lon"].max()
if pd.isna(lon_cutoff):
    lon_cutoff = stations_sorted["lon"].iloc[0]

stations["region"] = np.where(stations["lon"] <= lon_cutoff, "Western GOA", "Other")
n_west  = (stations["region"] == "Western GOA").sum()
n_other = (stations["region"] == "Other").sum()
west_frac = stations.loc[stations["region"] == "Western GOA", count_col].sum() / total

print(f"\nDetection-weighted western cutoff: {lon_cutoff:.2f}°W")
print(f"Western stations (n={n_west}, {west_frac*100:.1f}% of detections):")
print(stations[stations["region"] == "Western GOA"][["station_code", "lon", count_col]].sort_values("lon").to_string(index=False))
print(f"\nOther stations (n={n_other})")

west_counts  = stations.loc[stations["region"] == "Western GOA", count_col].values
other_counts = stations.loc[stations["region"] == "Other",       count_col].values

# ── Statistical test: one-tailed Mann-Whitney U ──────────────────────────────
stat, p_value = stats.mannwhitneyu(west_counts, other_counts, alternative="greater")
p_text     = f"p = {p_value:.3f}" if p_value >= 0.001 else "p < 0.001"
sig_symbol = "***" if p_value < 0.001 else ("**" if p_value < 0.01 else
             ("*"   if p_value < 0.05  else "ns"))
med_west  = np.median(west_counts)
med_other = np.median(other_counts)
print(f"\nMann-Whitney U = {stat:.1f}, {p_text} (one-tailed, Western > Other)")

# ── Monthly histogram data (mean daily detections, full deployment) ───────────
daily_counts  = filtered.groupby("date").size().reset_index(name="n")
daily_counts["yearmonth"] = daily_counts["date"].dt.to_period("M")
all_yearmonths = sorted(daily_counts["yearmonth"].unique())
month_names    = [pd.Period(ym).to_timestamp().strftime("%b '%y")
                  for ym in all_yearmonths]
month_counts   = daily_counts.groupby("yearmonth")["n"].mean().reindex(all_yearmonths)

# ── Figure layout: map (left) | histogram + boxplot (right) ─────────────────
fig = plt.figure(figsize=(18, 10), facecolor="white")
fig.suptitle(
    "Northwest Pacific Whale Call Detections — Gulf of Alaska 2018",
    fontsize=26, fontweight="bold", y=0.98
)

gs_outer = fig.add_gridspec(
    1, 2, width_ratios=[3, 1.4],
    left=0.02, right=0.97, bottom=0.06, top=0.93,
    wspace=0.06
)
gs_right = gs_outer[1].subgridspec(2, 1, hspace=0.42)

# ── MAP ───────────────────────────────────────────────────────────────────────
proj = ccrs.LambertConformal(
    central_longitude=-155, central_latitude=54,
    standard_parallels=(50, 58)
)
ax_map = fig.add_subplot(gs_outer[0], projection=proj)
ax_map.set_extent([-167, -146, 50, 60], crs=ccrs.PlateCarree())

ax_map.add_feature(cfeature.LAND,      facecolor="#d9cfc0", zorder=1)
ax_map.add_feature(cfeature.OCEAN,     facecolor="#cce5f0", zorder=0)
ax_map.add_feature(cfeature.COASTLINE, linewidth=0.7, edgecolor="0.3", zorder=2)
ax_map.add_feature(cfeature.BORDERS,   linewidth=0.5, edgecolor="0.5", zorder=2)
ax_map.gridlines(
    draw_labels=True, linewidth=0.4, color="gray", alpha=0.5,
    xlocs=range(-170, -140, 5), ylocs=range(48, 62, 2)
)

# Colorbar: fixed range across full data, linear scale using viridis
vmin = stations[count_col].min()
vmax = stations[count_col].max()
norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
cmap = plt.cm.viridis

# Region boundary
ax_map.plot(
    [lon_cutoff, lon_cutoff], [49, 61],
    color="crimson", linewidth=1.8, linestyle="--", alpha=0.7,
    transform=ccrs.PlateCarree(), zorder=3
)

# Plot stations — pass raw counts, let norm+cmap do the coloring
sc_west = ax_map.scatter(
    stations.loc[stations["region"] == "Western GOA", "lon"],
    stations.loc[stations["region"] == "Western GOA", "lat"],
    c=stations.loc[stations["region"] == "Western GOA", count_col],
    cmap=cmap, norm=norm,
    s=160, marker="^", edgecolors="crimson", linewidths=1.8,
    transform=ccrs.PlateCarree(), zorder=4,
)
sc_other = ax_map.scatter(
    stations.loc[stations["region"] == "Other", "lon"],
    stations.loc[stations["region"] == "Other", "lat"],
    c=stations.loc[stations["region"] == "Other", count_col],
    cmap=cmap, norm=norm,
    s=130, marker="o", edgecolors="0.25", linewidths=0.8,
    transform=ccrs.PlateCarree(), zorder=4,
)

# Colorbar
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])
cbar = plt.colorbar(sm, ax=ax_map, orientation="horizontal",
                    pad=0.05, shrink=0.55, aspect=30)
cbar.set_label(count_label, fontsize=17)
cbar.ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))

legend_elements = [
    plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="0.5",
               markeredgecolor="crimson", markeredgewidth=1.8,
               markersize=11, label=f"Western GOA (n={n_west})"),
    plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="0.5",
               markeredgecolor="0.25", markeredgewidth=0.8,
               markersize=11, label=f"Other (n={n_other})"),
    plt.Line2D([0], [0], color="crimson", linewidth=1.8, linestyle="--",
               label=f"Region boundary ({lon_cutoff:.1f}°W)"),
]
ax_map.legend(handles=legend_elements, loc="lower left", fontsize=16,
              framealpha=0.88, edgecolor="0.5")
ax_map.set_title("Station Locations & Detection Counts", fontsize=22, pad=8)

# ── MONTHLY HISTOGRAM ─────────────────────────────────────────────────────────
ax_hist = fig.add_subplot(gs_right[0])
bars = ax_hist.bar(
    range(len(all_yearmonths)), month_counts.values,
    color="#2196F3", edgecolor="white", linewidth=0.6, width=0.75
)
ax_hist.set_xticks(range(len(all_yearmonths)))
ax_hist.set_xticklabels(month_names, fontsize=11, rotation=45, ha="right")
ax_hist.set_ylabel("Mean daily detections", fontsize=15)
ax_hist.set_title("Mean Daily Detections by Month", fontsize=18, pad=6)
ax_hist.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
ax_hist.spines[["top", "right"]].set_visible(False)

# ── REGIONAL BOXPLOT ──────────────────────────────────────────────────────────
ax_box = fig.add_subplot(gs_right[1])
bp = ax_box.boxplot(
    [west_counts, other_counts],
    tick_labels=["Western\nGOA", "Other"],
    patch_artist=True,
    widths=0.45,
    medianprops=dict(color="black", linewidth=2),
    whiskerprops=dict(linewidth=1.2),
    capprops=dict(linewidth=1.2),
    flierprops=dict(marker="o", markersize=4, linestyle="none",
                    markeredgecolor="0.5"),
)
box_colors = ["#e63946", "#457b9d"]
for patch, color in zip(bp["boxes"], box_colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.75)

for i, med in enumerate(zip([med_west, med_other]), start=1):
    ax_box.text(i, med[0] * 1.04, f"{int(med[0]):,}",
                ha="center", va="bottom", fontsize=15, fontweight="bold")

y_top = max(west_counts.max(), other_counts.max())
bar_y = y_top * 1.08
ax_box.plot([1, 1, 2, 2],
            [bar_y * 0.93, bar_y, bar_y, bar_y * 0.93],
            color="black", linewidth=1)
ax_box.text(1.5, bar_y * 1.02, f"{sig_symbol}  ({p_text})",
            ha="center", va="bottom", fontsize=16)

ax_box.set_ylabel(count_label, fontsize=16)
ax_box.set_title("Regional Comparison", fontsize=20, pad=6)
ax_box.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
ax_box.spines[["top", "right"]].set_visible(False)

summary = (
    f"Mann-Whitney U test\n"
    f"U = {stat:.0f},  {p_text}\n"
    f"(one-tailed: Western > Other)\n\n"
    f"Median:\n"
    f"  Western: {int(med_west):,}\n"
    f"  Other:   {int(med_other):,}"
)
ax_box.text(0.03, 0.97, summary, transform=ax_box.transAxes,
            fontsize=15, va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="lightyellow",
                      edgecolor="0.7", alpha=0.9))

# ── Save ──────────────────────────────────────────────────────────────────────
out_path = OUT_DIR / "nwp_detection_analysis.png"
fig.savefig(out_path, dpi=300, bbox_inches="tight")
print(f"\nFigure saved → {out_path}")
plt.close(fig)

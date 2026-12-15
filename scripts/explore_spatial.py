"""
Two exploratory analyses:
  1. Western-most 25% of detections broken down by month (vs. other stations).
  2. Closest-to-land 25% of detections — stats + map.

Reuses the same filters as the main script:
  peak_signal > 190, station depth >= 500 m, scaling applied.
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
import cartopy.io.shapereader as shpreader
from shapely.geometry import Point
from shapely.ops import nearest_points
import shapely.ops
from scipy import stats

# ── Paths ────────────────────────────────────────────────────────────────────
DATA_DIR     = pathlib.Path("/home/jovyan/repos/ClaireNWP/data/ClaireNWP")
SCALING_FILE = pathlib.Path("/home/jovyan/repos/ClaireNWP/data/Scaling_Info/scaling_factors.csv")
QC_FILE      = pathlib.Path("/home/jovyan/repos/ClaireNWP/data/ClaireNWP/station_qc.csv")
OUT_DIR      = pathlib.Path("/home/jovyan/repos/ClaireNWP/outputs/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

PEAK_THRESHOLD = 190
DEPTH_MIN_M    = 500.0

# ── Station metadata (lat, lon, depth_m) ─────────────────────────────────────

meta_df = (pd.read_csv(SCALING_FILE)
           .rename(columns={"station": "station_code", "latitude": "lat",
                             "longitude": "lon", "water_depth_m": "depth_m"})
           [["station_code", "lat", "lon", "depth_m", "scaling_factor"]])
meta_df = meta_df[meta_df["depth_m"] >= DEPTH_MIN_M].reset_index(drop=True)
_reliable = set(pd.read_csv(QC_FILE).loc[lambda x: x["reliable"], "station"])
meta_df = meta_df[meta_df["station_code"].isin(_reliable)].reset_index(drop=True)

# ── Load data ─────────────────────────────────────────────────────────────────
print("Loading data...")
all_data = pd.read_csv(DATA_DIR / "all_NWPdets.csv",
                     usecols=["station_code", "peak_signal", "start_time"])

valid_stations = set(meta_df["station_code"])
filtered = all_data[
    (all_data["peak_signal"] > PEAK_THRESHOLD) &
    (all_data["station_code"].isin(valid_stations))
].copy()
filtered["month"] = pd.to_datetime(filtered["start_time"], utc=True).dt.month

# ── Per-station counts + scaling ──────────────────────────────────────────────
detections = filtered.groupby("station_code").size().reset_index(name="detections")
stations = meta_df.merge(detections, on="station_code", how="left")
stations["detections"] = stations["detections"].fillna(0).astype(int)
stations["detections_adj"] = stations["detections"] * stations["scaling_factor"]
count_col = "detections_adj"
print(f"Stations in analysis: {len(stations)}")

# ── Western boundary (detection-weighted 25%) ─────────────────────────────────
s = stations.sort_values("lon")
total = s[count_col].sum()
s["cum_frac"] = s[count_col].cumsum() / total
lon_cutoff = s.loc[s["cum_frac"] <= 0.25, "lon"].max()
stations["region_west"] = np.where(stations["lon"] <= lon_cutoff, "Western GOA", "Other")
n_west  = (stations["region_west"] == "Western GOA").sum()
n_other = (stations["region_west"] == "Other").sum()
print(f"Western cutoff: {lon_cutoff:.2f}°W  ({n_west} west, {n_other} other)")

# ── Distance to nearest land (degrees → km approx) ───────────────────────────
print("Computing distance to nearest land...")
land_shp  = shpreader.natural_earth(resolution="10m", category="physical", name="land")
land_geom = shapely.ops.unary_union(list(shpreader.Reader(land_shp).geometries()))

def dist_to_land_km(lat, lon):
    pt = Point(lon, lat)
    if land_geom.contains(pt):
        return 0.0
    nearest = nearest_points(pt, land_geom.boundary)[1]
    dlat = (nearest.y - lat) * 111.32
    dlon = (nearest.x - lon) * 111.32 * np.cos(np.radians(lat))
    return float(np.sqrt(dlat**2 + dlon**2))

stations["dist_land_km"] = stations.apply(
    lambda r: dist_to_land_km(r["lat"], r["lon"]), axis=1
)

# ── Land-proximity boundary (detection-weighted closest 25%) ──────────────────
s2 = stations.sort_values("dist_land_km")
s2["cum_frac2"] = s2[count_col].cumsum() / total
dist_cutoff = s2.loc[s2["cum_frac2"] <= 0.25, "dist_land_km"].max()
stations["region_land"] = np.where(
    stations["dist_land_km"] <= dist_cutoff, "Near land", "Offshore"
)
n_near   = (stations["region_land"] == "Near land").sum()
n_off    = (stations["region_land"] == "Offshore").sum()
near_frac = stations.loc[stations["region_land"] == "Near land", count_col].sum() / total
print(f"Land cutoff: {dist_cutoff:.1f} km  ({n_near} near, {n_off} offshore, {near_frac*100:.1f}% of detections)")

# ── Monthly detections by western region (only scaled stations) ───────────────
west_stations  = set(stations.loc[stations["region_west"] == "Western GOA", "station_code"])
other_stations = set(stations.loc[stations["region_west"] == "Other",       "station_code"])

month_order = [8, 9, 10, 11, 12, 1, 2, 3, 4]
month_names = ["Aug","Sep","Oct","Nov","Dec","Jan","Feb","Mar","Apr"]

# Raw counts per month per region (before scaling — scaling is per-station, applied below)
# Multiply each detection by its station's scaling factor
filtered_scaled = filtered[filtered["station_code"].isin(stations["station_code"])].copy()
sf_map = stations.set_index("station_code")["scaling_factor"].to_dict()
filtered_scaled["weight"] = filtered_scaled["station_code"].map(sf_map)

# Divide by station count so both groups are on a per-station basis
monthly_west  = (filtered_scaled[filtered_scaled["station_code"].isin(west_stations)]
                 .groupby("month")["weight"].sum().reindex(month_order, fill_value=0) / n_west)
monthly_other = (filtered_scaled[filtered_scaled["station_code"].isin(other_stations)]
                 .groupby("month")["weight"].sum().reindex(month_order, fill_value=0) / n_other)

# Chi-square test on raw counts (unscaled) for month × region independence
# Use only months present in month_order to avoid zero cells from June
ct_west  = filtered[filtered["station_code"].isin(west_stations) ].groupby("month").size().reindex(month_order, fill_value=0)
ct_other = filtered[filtered["station_code"].isin(other_stations)].groupby("month").size().reindex(month_order, fill_value=0)
# Drop any month where both groups are zero
mask = (ct_west.values + ct_other.values) > 0
chi2, p_chi2, dof, _ = stats.chi2_contingency(np.array([ct_west.values[mask], ct_other.values[mask]]))
print(f"\nChi-square (month × region): χ²={chi2:.1f}, df={dof}, p={p_chi2:.4f}")

# ── Mann-Whitney: near land vs offshore ──────────────────────────────────────
near_counts = stations.loc[stations["region_land"] == "Near land",  count_col].values
off_counts  = stations.loc[stations["region_land"] == "Offshore",   count_col].values
mw_stat, mw_p = stats.mannwhitneyu(near_counts, off_counts, alternative="greater")
mw_p_text  = f"p = {mw_p:.3f}" if mw_p >= 0.001 else "p < 0.001"
mw_sig     = "***" if mw_p < 0.001 else ("**" if mw_p < 0.01 else ("*" if mw_p < 0.05 else "ns"))
print(f"Mann-Whitney (near land > offshore): U={mw_stat:.0f}, {mw_p_text}")

# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 1 — Western 25% by month
# ═══════════════════════════════════════════════════════════════════════════════
proj = ccrs.LambertConformal(central_longitude=-155, central_latitude=54,
                              standard_parallels=(50, 58))

fig1, axes1 = plt.subplots(1, 2, figsize=(16, 7), facecolor="white",
                            gridspec_kw={"width_ratios": [1, 1.4]})
fig1.suptitle("Western GOA Detections by Month", fontsize=24, fontweight="bold", y=0.98)

# Map
ax_m1 = fig1.add_subplot(1, 2, 1, projection=proj)
axes1[0].remove()
ax_m1.set_position(axes1[0].get_position())
ax_m1.set_extent([-167, -146, 50, 60], crs=ccrs.PlateCarree())
ax_m1.add_feature(cfeature.LAND,      facecolor="#d9cfc0", zorder=1)
ax_m1.add_feature(cfeature.OCEAN,     facecolor="#cce5f0", zorder=0)
ax_m1.add_feature(cfeature.COASTLINE, linewidth=0.7, edgecolor="0.3", zorder=2)
ax_m1.gridlines(draw_labels=True, linewidth=0.4, color="gray", alpha=0.5,
                xlocs=range(-170,-140,5), ylocs=range(48,62,2))
ax_m1.plot([lon_cutoff, lon_cutoff], [49, 61], color="crimson",
           linewidth=1.8, linestyle="--", alpha=0.7,
           transform=ccrs.PlateCarree(), zorder=3)

norm1 = mcolors.Normalize(vmin=stations[count_col].min(), vmax=stations[count_col].max())
cmap1 = plt.cm.viridis
for grp, marker, ec, lw in [("Western GOA","^","crimson",1.8), ("Other","o","0.25",0.8)]:
    sub = stations[stations["region_west"] == grp]
    ax_m1.scatter(sub["lon"], sub["lat"], c=sub[count_col],
                  cmap=cmap1, norm=norm1, s=140 if grp=="Western GOA" else 110,
                  marker=marker, edgecolors=ec, linewidths=lw,
                  transform=ccrs.PlateCarree(), zorder=4)

sm1 = plt.cm.ScalarMappable(cmap=cmap1, norm=norm1)
sm1.set_array([])
cb1 = plt.colorbar(sm1, ax=ax_m1, orientation="horizontal", pad=0.05, shrink=0.6, aspect=28)
cb1.set_label("Area-adj. detections", fontsize=16)
cb1.ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"{int(x):,}"))

leg1 = [plt.Line2D([0],[0], marker="^", color="w", markerfacecolor="0.5",
                   markeredgecolor="crimson", markeredgewidth=1.8, markersize=10,
                   label=f"Western GOA (n={n_west})"),
        plt.Line2D([0],[0], marker="o", color="w", markerfacecolor="0.5",
                   markeredgecolor="0.25", markeredgewidth=0.8, markersize=10,
                   label=f"Other (n={n_other})"),
        plt.Line2D([0],[0], color="crimson", linewidth=1.8, linestyle="--",
                   label=f"Boundary ({lon_cutoff:.1f}°W)")]
ax_m1.legend(handles=leg1, loc="lower left", fontsize=15, framealpha=0.88)
ax_m1.set_title("Station Locations", fontsize=18, pad=6)

# Grouped monthly bar chart
ax_hist1 = axes1[1]
x      = np.arange(len(month_order))
width  = 0.38
bars_w = ax_hist1.bar(x - width/2, monthly_west.values,  width, label="Western GOA",
                       color="#e63946", alpha=0.85, edgecolor="white", linewidth=0.5)
bars_o = ax_hist1.bar(x + width/2, monthly_other.values, width, label="Other",
                       color="#457b9d", alpha=0.85, edgecolor="white", linewidth=0.5)
ax_hist1.set_xticks(x)
ax_hist1.set_xticklabels(month_names, fontsize=16)
ax_hist1.set_ylabel("Mean area-adjusted detections per station", fontsize=17)
ax_hist1.set_title("Monthly Detections by Region (per station)", fontsize=20, pad=6)
ax_hist1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"{int(x):,}"))
ax_hist1.spines[["top","right"]].set_visible(False)
ax_hist1.legend(fontsize=16)

chi_text = (f"Chi-square test (month × region)\n"
            f"χ² = {chi2:.1f}, df = {dof}, p = {p_chi2:.4f}\n"
            f"{'Significant seasonal difference' if p_chi2 < 0.05 else 'No significant seasonal difference'}")
ax_hist1.text(0.97, 0.97, chi_text, transform=ax_hist1.transAxes,
              fontsize=15, va="top", ha="right",
              bbox=dict(boxstyle="round,pad=0.4", facecolor="lightyellow", edgecolor="0.7", alpha=0.9))

fig1.tight_layout()
out1 = OUT_DIR / "nwp_western_by_month.png"
fig1.savefig(out1, dpi=300, bbox_inches="tight")
print(f"\nFigure 1 saved → {out1}")
plt.close(fig1)

# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 2 — Closest-to-land 25%
# ═══════════════════════════════════════════════════════════════════════════════
fig2 = plt.figure(figsize=(16, 8), facecolor="white")
fig2.suptitle("Detections: Closest-to-Land 25% vs. Offshore", fontsize=24,
              fontweight="bold", y=0.98)

gs2 = fig2.add_gridspec(1, 2, width_ratios=[3, 1.2],
                         left=0.03, right=0.97, bottom=0.08, top=0.92, wspace=0.05)

# Map — color by distance to land
ax_m2 = fig2.add_subplot(gs2[0], projection=proj)
ax_m2.set_extent([-167, -146, 50, 60], crs=ccrs.PlateCarree())
ax_m2.add_feature(cfeature.LAND,      facecolor="#d9cfc0", zorder=1)
ax_m2.add_feature(cfeature.OCEAN,     facecolor="#cce5f0", zorder=0)
ax_m2.add_feature(cfeature.COASTLINE, linewidth=0.7, edgecolor="0.3", zorder=2)
ax_m2.gridlines(draw_labels=True, linewidth=0.4, color="gray", alpha=0.5,
                xlocs=range(-170,-140,5), ylocs=range(48,62,2))

norm2 = mcolors.Normalize(vmin=stations["dist_land_km"].min(),
                           vmax=stations["dist_land_km"].max())
cmap2 = plt.cm.RdYlBu_r  # red = near land, blue = far

for grp, marker, ec, lw, sz in [("Near land","^","crimson",1.8,160),
                                  ("Offshore","o","0.25",0.8,120)]:
    sub = stations[stations["region_land"] == grp]
    ax_m2.scatter(sub["lon"], sub["lat"],
                  c=sub["dist_land_km"], cmap=cmap2, norm=norm2,
                  s=sz, marker=marker, edgecolors=ec, linewidths=lw,
                  transform=ccrs.PlateCarree(), zorder=4)

sm2 = plt.cm.ScalarMappable(cmap=cmap2, norm=norm2)
sm2.set_array([])
cb2 = plt.colorbar(sm2, ax=ax_m2, orientation="horizontal", pad=0.05, shrink=0.55, aspect=30)
cb2.set_label("Distance to nearest land (km)", fontsize=17)

leg2 = [plt.Line2D([0],[0], marker="^", color="w", markerfacecolor="tomato",
                   markeredgecolor="crimson", markeredgewidth=1.8, markersize=10,
                   label=f"Near land ≤{dist_cutoff:.0f} km (n={n_near})"),
        plt.Line2D([0],[0], marker="o", color="w", markerfacecolor="steelblue",
                   markeredgecolor="0.25", markeredgewidth=0.8, markersize=10,
                   label=f"Offshore >{dist_cutoff:.0f} km (n={n_off})")]
ax_m2.legend(handles=leg2, loc="lower left", fontsize=16, framealpha=0.88)
ax_m2.set_title(f"Station Distance to Nearest Land  (cutoff: {dist_cutoff:.0f} km)", fontsize=18, pad=6)

# Boxplot
ax_b2 = fig2.add_subplot(gs2[1])
med_near = np.median(near_counts)
med_off  = np.median(off_counts)

bp2 = ax_b2.boxplot(
    [near_counts, off_counts],
    tick_labels=["Near\nland", "Offshore"],
    patch_artist=True, widths=0.45,
    medianprops=dict(color="black", linewidth=2),
    whiskerprops=dict(linewidth=1.2), capprops=dict(linewidth=1.2),
    flierprops=dict(marker="o", markersize=4, linestyle="none", markeredgecolor="0.5"),
)
for patch, color in zip(bp2["boxes"], ["#e63946","#457b9d"]):
    patch.set_facecolor(color); patch.set_alpha(0.75)

for i, med in enumerate([med_near, med_off], start=1):
    ax_b2.text(i, med * 1.04, f"{int(med):,}", ha="center", va="bottom",
               fontsize=15, fontweight="bold")

y_top = max(near_counts.max(), off_counts.max())
bar_y = y_top * 1.08
ax_b2.plot([1,1,2,2], [bar_y*0.93, bar_y, bar_y, bar_y*0.93], color="black", linewidth=1)
ax_b2.text(1.5, bar_y*1.02, f"{mw_sig}  ({mw_p_text})", ha="center", va="bottom", fontsize=16)

ax_b2.set_ylabel("Area-adjusted detections", fontsize=17)
ax_b2.set_title("Regional Comparison", fontsize=20, pad=6)
ax_b2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"{int(x):,}"))
ax_b2.spines[["top","right"]].set_visible(False)

summary2 = (f"Mann-Whitney U test\n"
            f"U = {mw_stat:.0f},  {mw_p_text}\n"
            f"(one-tailed: Near land > Offshore)\n\n"
            f"Median:\n"
            f"  Near land: {int(med_near):,}\n"
            f"  Offshore:  {int(med_off):,}")
ax_b2.text(0.03, 0.97, summary2, transform=ax_b2.transAxes,
           fontsize=15, va="top", ha="left",
           bbox=dict(boxstyle="round,pad=0.4", facecolor="lightyellow", edgecolor="0.7", alpha=0.9))

out2 = OUT_DIR / "nwp_nearland_analysis.png"
fig2.savefig(out2, dpi=300, bbox_inches="tight")
print(f"Figure 2 saved → {out2}")
plt.close(fig2)

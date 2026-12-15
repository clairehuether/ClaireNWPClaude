"""
7 maps (Jan–Jul 2019) showing per-station area-adjusted detections per day.
Shared log color scale across all months for direct comparison.
"""

import math
import pathlib
import numpy as np
import pandas as pd
import scipy.io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
import cartopy.crs as ccrs
import cartopy.feature as cfeature

DATA_DIR     = pathlib.Path("/home/jovyan/repos/ClaireNWP/data/ClaireNWP")
SCALING_FILE = pathlib.Path("/home/jovyan/repos/ClaireNWP/data/Scaling_Info/scaling_factors.csv")
QC_FILE      = pathlib.Path("/home/jovyan/repos/ClaireNWP/data/ClaireNWP/station_qc.csv")
OUT_DIR      = pathlib.Path("/home/jovyan/repos/ClaireNWP/outputs/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

PEAK_THRESHOLD = 190
DEPTH_MIN_M    = 500.0
YEAR           = 2019

# ── Station metadata ──────────────────────────────────────────────────────────
meta_df = (pd.read_csv(SCALING_FILE)
           .rename(columns={"station": "station_code", "latitude": "lat",
                             "longitude": "lon", "water_depth_m": "depth_m"})
           [["station_code", "lat", "lon", "depth_m", "scaling_factor"]])
meta_df = meta_df[meta_df["depth_m"] >= DEPTH_MIN_M].reset_index(drop=True)
_reliable = set(pd.read_csv(QC_FILE).loc[lambda x: x["reliable"], "station"])
meta_unreliable = meta_df[~meta_df["station_code"].isin(_reliable)].reset_index(drop=True)
meta_df = meta_df[meta_df["station_code"].isin(_reliable)].reset_index(drop=True)

# ── Load and filter detections ────────────────────────────────────────────────
print("Loading data...")
all_data = pd.read_csv(DATA_DIR / "all_NWPdets.csv",
                       usecols=["station_code", "peak_signal", "start_time"])
filtered = all_data[
    (all_data["peak_signal"] > PEAK_THRESHOLD) &
    (all_data["station_code"].isin(set(meta_df["station_code"])))
].copy()
filtered["dt"]        = pd.to_datetime(filtered["start_time"], utc=True)
filtered["date"]      = filtered["dt"].dt.normalize()

# ── Area-adj per station per recording day → monthly rate ─────────────────────
daily_det = (filtered.groupby(["station_code", "date"])
             .size().reset_index(name="detections"))
daily_det = daily_det.merge(meta_df[["station_code", "scaling_factor"]], on="station_code")
daily_det["det_adj"]   = daily_det["detections"] * daily_det["scaling_factor"]
daily_det["yearmonth"] = daily_det["date"].dt.to_period("M")

station_monthly = (daily_det.groupby(["station_code", "yearmonth"])
                   .agg(total_adj=("det_adj", "sum"), n_days=("date", "nunique"))
                   .reset_index())
station_monthly["det_per_day"] = station_monthly["total_adj"] / station_monthly["n_days"]

all_yearmonths = sorted(station_monthly["yearmonth"].unique())
MONTHS      = [ym for ym in all_yearmonths if ym.year == YEAR]
MONTH_NAMES = [pd.Period(ym).to_timestamp().strftime("%b %Y") for ym in MONTHS]

# Full grid: all reliable stations × selected yearmonths (0 for no detections)
grid = pd.MultiIndex.from_product(
    [meta_df["station_code"], MONTHS], names=["station_code", "yearmonth"]
).to_frame(index=False)
df = grid.merge(station_monthly[["station_code", "yearmonth", "det_per_day"]],
                on=["station_code", "yearmonth"], how="left")
df["det_per_day"] = df["det_per_day"].fillna(0)
df = df.merge(meta_df[["station_code", "lat", "lon"]], on="station_code")

# ── Load ETOPO bathymetry ─────────────────────────────────────────────────────
NC_PATH = pathlib.Path("/home/jovyan/repos/ClaireNWP/data/gebco_goa.nc")
_nc = scipy.io.netcdf_file(str(NC_PATH), 'r', mmap=False)
bathy_lat = _nc.variables['latitude'].data.copy()
bathy_lon = _nc.variables['longitude'].data.copy()
bathy_z   = _nc.variables['altitude'].data.copy().astype(float)
_nc.close()
bathy_ocean = np.where(bathy_z < 0, np.clip(bathy_z, -7000, 0), np.nan)

ocean_cmap = mcolors.LinearSegmentedColormap.from_list("ocean_bathy", [
    "#030d2a", "#0a2060", "#1a4090", "#2060a8",
    "#3090b0", "#50b0b8", "#80d0c0", "#b8e8d0", "#d8f0c0",
])
ocean_norm = mcolors.Normalize(vmin=-6000, vmax=0)

# ── Shared log color scale for station dots ───────────────────────────────────
VMIN = 0.1
vmax = df["det_per_day"].max()
norm = mcolors.LogNorm(vmin=VMIN, vmax=vmax)
viridis_light = mcolors.LinearSegmentedColormap.from_list(
    "viridis_light", plt.cm.viridis(np.linspace(0.15, 0.95, 256))
)

LABEL_CFG = (
    [{"left": i == 0, "bottom": False} for i in range(4)] +
    [{"left": i == 0, "bottom": True}  for i in range(3)]
)

# ── Figure: original 2×4 gridspec for top row; bottom 3 manually positioned ──
# Top row spans x: 0.005→0.92 (width 0.915), wspace=-0.38 → col width 0.32
# Same wspace for 3 bottom axes → w3=0.915/2.24=0.4085, overlap=0.38*0.4085=0.1552
# Row geometry (hspace=0.52 over 0.95→0.14): h=0.321, gap=0.167
# Bottom row: y0=0.14, height=0.321, top=0.461
# wspace=0.1 → top col width w=0.915/4.3=0.2128, gap=0.1*0.2128=0.0213
# Bottom 3 use the same w and gap → total_width=3*0.2128+2*0.0213=0.681
# Center bottom row under top row (center=0.4625): left=0.4625-0.681/2=0.122
BOT_Y0   = 0.28
BOT_H    = 0.321
BOT_W    = 0.2128
BOT_X0S  = [0.122, 0.3561, 0.5902]

proj = ccrs.LambertConformal(central_longitude=-155, central_latitude=54,
                              standard_parallels=(50, 58))
fig = plt.figure(figsize=(18, 10), facecolor="white")

gs = fig.add_gridspec(2, 4, hspace=0.52, wspace=0.1,
                      left=0.005, right=0.92, top=0.95, bottom=0.14)
top_axes = [fig.add_subplot(gs[0, i], projection=proj) for i in range(4)]
bot_axes  = [fig.add_axes([x0, BOT_Y0, BOT_W, BOT_H], projection=proj)
             for x0 in BOT_X0S]
axes = top_axes + bot_axes

for ax, month, name, lbl in zip(axes, MONTHS, MONTH_NAMES, LABEL_CFG):
    sub = df[df["yearmonth"] == month].copy()

    ax.set_extent([-163, -147, 51, 58], crs=ccrs.PlateCarree())

    ax.imshow(
        bathy_ocean,
        extent=[bathy_lon.min(), bathy_lon.max(), bathy_lat.min(), bathy_lat.max()],
        origin="lower", transform=ccrs.PlateCarree(),
        cmap=ocean_cmap, norm=ocean_norm,
        interpolation="bilinear", zorder=0
    )
    ax.add_feature(cfeature.LAND,      facecolor="#d9cfc0", zorder=1)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.7, edgecolor="0.3", zorder=2)
    ax.add_feature(cfeature.BORDERS,   linewidth=0.5, edgecolor="0.5", zorder=2)

    gl = ax.gridlines(
        draw_labels=True, linewidth=0.4, color="gray", alpha=0.5,
        xlocs=range(-160, -146, 4), ylocs=range(52, 59, 2),
        x_inline=False, y_inline=False
    )
    gl.top_labels    = False
    gl.right_labels  = False
    gl.left_labels   = lbl["left"]
    gl.bottom_labels = lbl["bottom"]
    gl.xlabel_style  = {"size": 11}
    gl.ylabel_style  = {"size": 11}

    ax.scatter(
        meta_unreliable["lon"], meta_unreliable["lat"],
        color="gray", s=30, edgecolors="0.2", linewidths=0.3,
        transform=ccrs.PlateCarree(), zorder=3, alpha=0.6
    )
    ax.scatter(
        sub["lon"], sub["lat"],
        c=sub["det_per_day"].clip(lower=VMIN),
        cmap=viridis_light, norm=norm,
        s=120, edgecolors="0.2", linewidths=1.5,
        transform=ccrs.PlateCarree(), zorder=4
    )
    ax.set_title(name, fontsize=20, fontweight="bold", pad=6)

    ax.annotate("", xy=(0.08, 0.86), xytext=(0.08, 0.75),
                xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", color="black", lw=1.5,
                                mutation_scale=14))
    ax.text(0.08, 0.88, "N", transform=ax.transAxes,
            ha="center", va="bottom", fontsize=13, fontweight="bold")

# ── Shared colorbar (log scale) — manual cax to avoid dual-gridspec conflicts ─
sm = plt.cm.ScalarMappable(cmap=viridis_light, norm=norm)
sm.set_array([])
# Maps span left=0.005 to right=0.92, center=0.4625; colorbar width=0.5 → left=0.2125
cax_det = fig.add_axes([0.2125, 0.14, 0.5, 0.025])
cbar = fig.colorbar(sm, cax=cax_det, orientation="horizontal")
cbar.set_label("Area-adjusted detections per recording day (log scale)", fontsize=15)
cbar.ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:g}"))
cbar.ax.tick_params(labelsize=13)

# ── Bathymetry colorbar — outside the maps (right=0.92, so start at 0.935) ───
cax_bathy = fig.add_axes([0.935, 0.28, 0.015, 0.67])
sm_bathy = plt.cm.ScalarMappable(cmap=ocean_cmap, norm=ocean_norm)
sm_bathy.set_array([])
cbar_bathy = fig.colorbar(sm_bathy, cax=cax_bathy, orientation="vertical")
cbar_bathy.set_label("Water depth (m)", fontsize=15, labelpad=8)
cbar_bathy.ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(abs(x))}"))
cbar_bathy.ax.tick_params(labelsize=12)

out = OUT_DIR / "nwp_monthly_maps_2019.png"
fig.savefig(out, dpi=300, bbox_inches="tight")
print(f"Figure saved → {out}")
plt.close(fig)

"""
15 maps (May 2018 – Jul 2019) showing per-station area-adjusted detections per day.
Shared log color scale across all months for direct comparison.
"""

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
MONTHS      = all_yearmonths
MONTH_NAMES = [pd.Period(ym).to_timestamp().strftime("%b %Y") for ym in MONTHS]

# Full grid: all reliable stations × all yearmonths (0 for no detections)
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
# Mask land; clip depth floor at -7000 m
bathy_ocean = np.where(bathy_z < 0, np.clip(bathy_z, -7000, 0), np.nan)

# Colormap: dark navy (deep) → teal → light yellow-green (shelf), matching reference
ocean_cmap = mcolors.LinearSegmentedColormap.from_list("ocean_bathy", [
    "#030d2a",  # ~7000 m — very dark navy
    "#0a2060",  # ~5000 m — dark navy
    "#1a4090",  # ~4000 m — dark blue
    "#2060a8",  # ~3000 m — medium blue
    "#3090b0",  # ~2000 m — blue-teal
    "#50b0b8",  # ~1000 m — teal
    "#80d0c0",  # ~500 m  — light teal
    "#b8e8d0",  # ~200 m  — very light teal-green
    "#d8f0c0",  # ~0 m    — light yellow-green (shelf)
])
ocean_norm = mcolors.Normalize(vmin=-6000, vmax=0)

# ── Shared log color scale for station dots ───────────────────────────────────
VMIN = 0.1  # floor for log scale; zero-detection stations clipped to this
vmax = df["det_per_day"].max()
norm = mcolors.LogNorm(vmin=VMIN, vmax=vmax)
viridis_light = mcolors.LinearSegmentedColormap.from_list(
    "viridis_light", plt.cm.viridis(np.linspace(0.15, 0.95, 256))
)

# Left labels on column 0; bottom labels on bottom row (row 2)
n_cols, n_rows = 5, 3
LABEL_CFG = [{"left": (i % n_cols == 0), "bottom": (i // n_cols == n_rows - 1)}
             for i in range(len(MONTHS))]

# ── Figure: 3 rows × 5 cols ───────────────────────────────────────────────────
proj = ccrs.LambertConformal(central_longitude=-155, central_latitude=54,
                              standard_parallels=(50, 58))
fig = plt.figure(figsize=(22, 14), facecolor="white")

gs = fig.add_gridspec(n_rows, n_cols, hspace=0.52, wspace=-0.38,
                       left=0.005, right=0.92, top=0.95, bottom=0.14)
axes = [fig.add_subplot(gs[i // n_cols, i % n_cols], projection=proj)
        for i in range(len(MONTHS))]

for ax, month, name, lbl in zip(axes, MONTHS, MONTH_NAMES, LABEL_CFG):
    sub = df[df["yearmonth"] == month].copy()

    ax.set_extent([-163, -147, 51, 58], crs=ccrs.PlateCarree())

    # Continuous bathymetry raster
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

    # Lat/lon gridlines with selective labels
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

    # Unreliable stations — gray background dots
    ax.scatter(
        meta_unreliable["lon"], meta_unreliable["lat"],
        color="gray", s=30, edgecolors="0.2", linewidths=0.3,
        transform=ccrs.PlateCarree(), zorder=3, alpha=0.6
    )

    # Reliable station dots (clip to VMIN so log scale handles zero-detection stations)
    ax.scatter(
        sub["lon"], sub["lat"],
        c=sub["det_per_day"].clip(lower=VMIN),
        cmap=viridis_light, norm=norm,
        s=120, edgecolors="0.2", linewidths=1.5,
        transform=ccrs.PlateCarree(), zorder=4
    )
    ax.set_title(name, fontsize=20, fontweight="bold", pad=6)

    # North arrow
    ax.annotate("", xy=(0.08, 0.86), xytext=(0.08, 0.75),
                xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", color="black", lw=1.5,
                                mutation_scale=14))
    ax.text(0.08, 0.88, "N", transform=ax.transAxes,
            ha="center", va="bottom", fontsize=13, fontweight="bold")

# ── Shared colorbar (log scale) ───────────────────────────────────────────────
sm = plt.cm.ScalarMappable(cmap=viridis_light, norm=norm)
sm.set_array([])
cbar = fig.colorbar(sm, ax=axes, orientation="horizontal",
                    pad=0.12, shrink=0.4, aspect=35, anchor=(0.5, 1.0))
cbar.set_label("Area-adjusted detections per recording day (log scale)", fontsize=15)
cbar.ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:g}"))
cbar.ax.tick_params(labelsize=13)

# ── Bathymetry colorbar (vertical, right margin) ──────────────────────────────
cax_bathy = fig.add_axes([0.885, 0.26, 0.012, 0.56])
sm_bathy = plt.cm.ScalarMappable(cmap=ocean_cmap, norm=ocean_norm)
sm_bathy.set_array([])
cbar_bathy = fig.colorbar(sm_bathy, cax=cax_bathy, orientation="vertical")
cbar_bathy.set_label("Water depth (m)", fontsize=15, labelpad=8)
cbar_bathy.ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(abs(x))}"))
cbar_bathy.ax.tick_params(labelsize=12)


out = OUT_DIR / "nwp_monthly_maps.png"
fig.savefig(out, dpi=300, bbox_inches="tight")
print(f"Figure saved → {out}")
plt.close(fig)

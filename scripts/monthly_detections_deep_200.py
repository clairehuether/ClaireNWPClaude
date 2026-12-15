"""
Monthly detections bar chart for deep stations (≥500 m), peak_signal > 200.
Uses area-adjusted counts (raw × scaling_factor).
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
OUT_DIR      = pathlib.Path("/home/jovyan/repos/ClaireNWP/outputs/figures")

PEAK_THRESHOLD = 200
DEPTH_MIN_M    = 500.0

STATION_META = {
    "LA21": (54.3691, -155.0735,  5113.0), "LA25": (54.8901, -155.9408,  2622.0),
    "LA26": (54.5129, -156.2561,  5103.0), "LA28": (54.8983, -156.6030,  1852.0),
    "LA30": (54.6727, -157.4203,  1564.0), "LA32": (54.4982, -157.8522,  1595.0),
    "LA33": (54.1528, -158.1143,  4478.0), "LA34": (54.0449, -158.5881,  4612.0),
    "LA39": (56.8827, -151.0011,  1628.0), "LD35": (54.2495, -158.8720,  1993.0),
    "LD36": (55.2524, -155.7525,   935.0), "LD37": (55.6764, -151.1005,  4826.0),
    "LD40": (56.3037, -152.4102,  1055.0), "LD41": (54.5219, -153.4074,  4284.0),
    "LD45": (54.1025, -159.8829,  2019.0), "WD46": (55.5214, -149.7037,  4349.0),
    "WD47": (54.9514, -150.4448,  3999.0), "WD48": (56.6274, -151.7313,  1324.0),
    "WD49": (54.3991, -151.8995,  4091.0), "WD50": (55.4495, -152.3918,  4987.0),
    "WD51": (55.9051, -152.7718,  4361.0), "WD52": (54.0466, -159.3462,  2564.0),
    "WD53": (53.7794, -153.4229,  4646.0), "WD55": (55.7616, -153.6628,  1284.0),
    "WD56": (55.3223, -154.0471,  4060.0), "WD57": (54.7364, -154.4343,  5053.0),
    "WD58": (53.9062, -155.0353,  4493.0), "WD59": (53.3837, -155.7994,  4550.0),
    "WD60": (52.6449, -156.5798,  4519.0), "WD61": (54.6476, -156.8683,  2067.0),
    "WD62": (53.3620, -157.3319,  4626.0), "WD64": (52.0011, -158.6916,  4754.0),
    "WD65": (52.8991, -158.9124,  4718.0), "WD66": (53.3145, -159.6176,  4941.0),
    "WD67": (52.1626, -160.0358,  4652.0), "WD68": (52.9176, -160.0811,  4715.0),
    "WD69": (53.7821, -160.3429,  3896.0), "WD70": (56.5411, -151.2344,  3253.0),
    "WS71": (56.1570, -153.0789,  1555.0), "WS72": (56.2577, -151.8106,  4142.0),
    "WS74": (54.3692, -159.3616,   903.0), "WS75": (54.1796, -160.2569,  1109.0),
}

meta_df = pd.DataFrame.from_dict(
    STATION_META, orient="index", columns=["lat", "lon", "depth_m"]
).reset_index(names="station_code")
meta_df = meta_df[meta_df["depth_m"] >= DEPTH_MIN_M].copy()

print("Loading data...")
all_data = pd.read_csv(DATA_DIR / "all_NWPdets.csv",
                     usecols=["station_code", "peak_signal", "start_time"])
all_data["month"] = pd.to_datetime(all_data["start_time"], utc=True).dt.month
filtered = all_data[
    (all_data["peak_signal"] > PEAK_THRESHOLD) &
    (all_data["station_code"].isin(set(meta_df["station_code"])))
].copy()

# Area-adjusted per station per month
det_monthly = filtered.groupby(["station_code", "month"]).size().reset_index(name="detections")
scaling_df  = pd.read_csv(SCALING_FILE).rename(columns={"station": "station_code"})
df = (det_monthly
      .merge(meta_df, on="station_code", how="inner")
      .merge(scaling_df[["station_code", "scaling_factor"]], on="station_code", how="inner"))
df["detections_adj"] = df["detections"] * df["scaling_factor"]

month_order = [8, 9, 10, 11, 12, 1, 2, 3, 4]
month_names = ["Aug", "Sep", "Oct", "Nov", "Dec", "Jan", "Feb", "Mar", "Apr"]
df = df[df["month"].isin(month_order)].copy()

monthly_totals = df.groupby("month")["detections_adj"].sum().reindex(month_order)

groups = [df.loc[df["month"] == m, "detections_adj"].values for m in month_order]
h_stat, kw_p = stats.kruskal(*groups)
n_months = len(month_order)

# ── Figure: two panels ────────────────────────────────────────────────────────
fig, (ax_bar, ax_box) = plt.subplots(
    1, 2, figsize=(18, 6), facecolor="white",
    gridspec_kw={"wspace": 0.35}
)

# ── Left: bar chart ───────────────────────────────────────────────────────────
ax_bar.bar(range(n_months), monthly_totals.values,
           color="#2a6ebb", edgecolor="white", linewidth=0.6)
ax_bar.set_xticks(range(n_months))
ax_bar.set_xticklabels(month_names, fontsize=11)
ax_bar.set_ylabel("Total area-adjusted detections", fontsize=11)
ax_bar.set_title(
    "Total Detections by Month\n"
    f"Deep stations ≥500 m  |  peak_signal > {PEAK_THRESHOLD}  |  n = {meta_df.shape[0]} stations",
    fontsize=12, fontweight="bold"
)
ax_bar.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
ax_bar.spines[["top", "right"]].set_visible(False)
ax_bar.tick_params(axis="both", labelsize=10)

p_text = f"p = {kw_p:.4f}" if kw_p >= 0.0001 else "p < 0.0001"
ax_bar.text(0.98, 0.97,
            f"Kruskal-Wallis H = {h_stat:.2f}\n{p_text}",
            transform=ax_bar.transAxes, fontsize=9, va="top", ha="right",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                      edgecolor="0.6", alpha=0.9))

# ── Right: boxplot ────────────────────────────────────────────────────────────
ax_box.boxplot(
    groups,
    tick_labels=month_names,
    patch_artist=True,
    medianprops=dict(color="black", linewidth=2),
    boxprops=dict(facecolor="#aec6e8", linewidth=1.2),
    whiskerprops=dict(linewidth=1.2),
    capprops=dict(linewidth=1.2),
    flierprops=dict(marker="o", markersize=4, alpha=0.5,
                    markerfacecolor="#2a6ebb", markeredgewidth=0),
)

ax_box.set_ylabel("Area-adjusted detections per station", fontsize=11)
ax_box.set_title(
    "Per-Station Detections by Month\n(box = middle 50% of stations, line = median)",
    fontsize=12, fontweight="bold"
)
ax_box.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
ax_box.spines[["top", "right"]].set_visible(False)
ax_box.tick_params(axis="both", labelsize=10)

out = OUT_DIR / "nwp_monthly_detections_deep_200.png"
fig.savefig(out, dpi=300, bbox_inches="tight")
print(f"Figure saved → {out}")
plt.close(fig)

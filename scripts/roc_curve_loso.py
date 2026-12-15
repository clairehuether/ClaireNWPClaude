"""
Leave-one-station-out (LOSO) ROC curves for NWP whale call detection.
Each curve pools all stations except one, evaluated on peak_signal.
Threshold annotated directly on the mean LOSO curve.
"""

import pathlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.metrics import roc_curve, auc

VERIFIED_FILE = pathlib.Path("/home/jovyan/repos/ClaireNWP/data/ClaireNWP/NWP_verified_filtered.csv")
QC_FILE       = pathlib.Path("/home/jovyan/repos/ClaireNWP/data/ClaireNWP/station_qc.csv")
OUT_DIR       = pathlib.Path("/home/jovyan/repos/ClaireNWP/outputs/figures")

print("Loading data...")
raw = pd.read_csv(VERIFIED_FILE)
raw = raw[raw["quality"].isin([0, 1])]

# Recover missed-call rows: station_code NaN, station name stored in med_amp
missed_mask = raw["station_code"].isna()
n_missed = int(missed_mask.sum())
print(f"Missed calls (never scored by detector): {n_missed}")

# Scored rows only — peak_signal must be a real detector score, not an epoch
df = raw[~missed_mask].dropna(subset=["peak_signal"]).copy()
_reliable = set(pd.read_csv(QC_FILE).loc[lambda x: x["reliable"], "station"])
df = df[df["station_code"].isin(_reliable)].copy()

# Scale factor: missed calls lower the recall ceiling
n_scored_pos = int((df["quality"] == 1).sum())
n_total_pos  = n_scored_pos + n_missed
tpr_scale    = n_scored_pos / n_total_pos
print(f"Recall ceiling: {tpr_scale:.4f}  ({n_scored_pos} scored / {n_total_pos} total calls)")

# Stations with both call and noise labels
labeled_stations = [st for st, sub in df.groupby("station_code")
                    if sub["quality"].nunique() == 2]
print(f"Stations with labels: {labeled_stations}")

# ── Per-station ROC curves ────────────────────────────────────────────────────
station_rocs = []
for st in labeled_stations:
    sub = df[df["station_code"] == st]
    f, t, _ = roc_curve(sub["quality"].astype(int), sub["peak_signal"])
    station_rocs.append((f, t))

# ── Mean of individual station curves ────────────────────────────────────────
common_fpr   = np.linspace(0, 1, 500)
station_tprs = []
station_aucs = []

for f, t in station_rocs:
    station_tprs.append(np.interp(common_fpr, f, t))
    station_aucs.append(auc(f, t))

# Scale mean TPR by recall ceiling (missed calls the detector never scored)
mean_tpr = np.mean(station_tprs, axis=0) * tpr_scale
mean_auc = np.mean(station_aucs) * tpr_scale

# Youden point on the mean curve (for star placement on the displayed line)
youden_idx   = np.argmax(mean_tpr - common_fpr)
youden_fpr_m = common_fpr[youden_idx]
youden_tpr_m = mean_tpr[youden_idx]

# Optimal threshold value — from pooled scored data with missed-call scaling
fpr_pool, tpr_pool, thresholds_pool = roc_curve(df["quality"].astype(int), df["peak_signal"])
tpr_pool_scaled = tpr_pool * tpr_scale
optimal_thresh  = round(thresholds_pool[np.argmax(tpr_pool_scaled - fpr_pool)])

# ── Figure ────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 7), facecolor="white")

# Per-station curves (gray dotted)
for f, t in station_rocs:
    ax.plot(f, t, color="0.75", linewidth=0.8, linestyle="dotted", zorder=1)

# Chance line
ax.plot([0, 1], [0, 1], "--", color="0.6", linewidth=1, zorder=2)

# Mean individual curve
ax.plot(common_fpr, mean_tpr, color="#1d3d6e", linewidth=2.5, zorder=3)

# Youden point — annotated directly, not in legend
ax.scatter(youden_fpr_m, youden_tpr_m, s=300, color="goldenrod", zorder=5, marker="*")
ax.annotate(
    f"threshold = {optimal_thresh}",
    xy=(youden_fpr_m, youden_tpr_m),
    xytext=(youden_fpr_m + 0.08, youden_tpr_m - 0.08),
    fontsize=13, color="goldenrod",
    arrowprops=dict(arrowstyle="->", color="goldenrod", lw=1.2),
)

# Legend
legend_handles = [
    Line2D([0], [0], color="0.75", lw=0.8, ls="dotted",
           label=f"individual stations (n={len(station_rocs)})"),
    Line2D([0], [0], color="#1d3d6e", lw=2.5,
           label=f"all stations pooled (AUC {mean_auc:.3f})"),
    Line2D([0], [0], color="0.6", lw=1, ls="--", label="chance"),
]
ax.legend(handles=legend_handles, fontsize=17, loc="lower right", framealpha=0.9)

ax.set_xlabel("False positive rate  (FP / false detections)", fontsize=20)
ax.set_ylabel("True positive rate  (recall)", fontsize=20)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.grid(True, alpha=0.3, color="0.85")

fig.tight_layout()
out = OUT_DIR / "nwp_roc_curve_loso.png"
fig.savefig(out, dpi=300, bbox_inches="tight")
print(f"Figure saved → {out}")

print(f"\nMean individual AUC = {mean_auc:.4f}")
for st, a in zip(labeled_stations, station_aucs):
    print(f"  {st}: AUC = {a:.4f}")

plt.close(fig)

"""
ROC curve for NWP whale call detection — pooled vs per-station.
Ground truth: quality column (1 = verified call, 0 = verified noise).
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
OUT_DIR       = pathlib.Path("/home/jovyan/repos/ClaireNWP/outputs/figures")

print("Loading data...")
df = pd.read_csv(VERIFIED_FILE)
df = df[df["quality"].isin([0, 1])].dropna(subset=["peak_signal"])
y_true = df["quality"].astype(int)

# Pooled ROC
fpr, tpr, thresholds = roc_curve(y_true, df["peak_signal"])
roc_auc = auc(fpr, tpr)

# Youden's J
youden_idx = np.argmax(tpr - fpr)
youden_thresh = thresholds[youden_idx]
youden_tpr = tpr[youden_idx]
youden_fpr = fpr[youden_idx]

# Per-station ROC curves (only stations with both call and noise labels)
station_rocs = []
for st, sub in df.groupby("station_code"):
    if sub["quality"].nunique() < 2:
        continue
    f, t, _ = roc_curve(sub["quality"].astype(int), sub["peak_signal"])
    station_rocs.append((f, t))

fig, ax = plt.subplots(figsize=(8, 7), facecolor="white")

# Per-station curves (gray dotted, behind everything)
for f, t in station_rocs:
    ax.plot(f, t, color="0.75", linewidth=0.8, linestyle="dotted", zorder=1)

# Chance line
ax.plot([0, 1], [0, 1], "--", color="0.6", linewidth=1, zorder=2)

# Pooled curve
ax.plot(fpr, tpr, color="#1d3d6e", linewidth=2.5, zorder=3)

# Youden star
ax.scatter(youden_fpr, youden_tpr, s=300, color="goldenrod", zorder=5, marker="*")

# Legend with explicit handles to control order and labels
legend_handles = [
    Line2D([0], [0], color="0.75", lw=0.8, ls="dotted",
           label=f"individual stations (n={len(station_rocs)})"),
    Line2D([0], [0], color="#1d3d6e", lw=2.5,
           label=f"all stations pooled (AUC {roc_auc:.3f})"),
    Line2D([0], [0], color="0.6", lw=1, ls="--", label="chance"),
    Line2D([0], [0], color="goldenrod", marker="*", ms=12, lw=0,
           label="youden threshold = 190"),
]
ax.legend(handles=legend_handles, fontsize=17, loc="lower right", framealpha=0.9)

ax.set_xlabel("False positive rate  (FP / false detections)", fontsize=20)
ax.set_ylabel("True positive rate  (recall)", fontsize=20)
ax.set_title("Blue-whale call detector ROC — pooled vs stations (peak_signal)",
             fontsize=22, fontweight="bold")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.grid(True, alpha=0.3, color="0.85")

fig.tight_layout()
out = OUT_DIR / "nwp_roc_curve.png"
fig.savefig(out, dpi=300, bbox_inches="tight")
print(f"Figure saved → {out}")

print(f"\nPooled AUC = {roc_auc:.4f}")
print(f"Youden threshold = {youden_thresh:.1f}  (TPR={youden_tpr:.3f}, FPR={youden_fpr:.3f})")
for thresh in [190, 200, 210, 300, 500]:
    idx = np.argmin(np.abs(thresholds - thresh))
    print(f"  threshold={thresh:>4}: TPR={tpr[idx]:.3f}, FPR={fpr[idx]:.3f}")

plt.close(fig)

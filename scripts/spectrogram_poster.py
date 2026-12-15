"""
Poster-quality spectrogram of blue whale NW Pacific B calls.
Station LA21, 2018-09-04T04:30:00 UTC, 30-minute window.
Downloads waveform from EarthScope (IRIS), computes spectrogram with scipy.
"""

import pathlib
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.ticker as mticker
from scipy import signal as scipy_signal

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from obspy.clients.fdsn import Client
    from obspy import UTCDateTime

OUT_DIR = pathlib.Path("/home/jovyan/repos/ClaireNWP/outputs/figures")

STARTTIME   = UTCDateTime("2018-09-04T04:30:00")
DURATION    = 1800          # seconds
STATION     = "LA21"
NETWORK     = "XO"
CHANNEL     = "HHZ"
FREQ_MIN    = 12.0
FREQ_MAX    = 25.0
WINDOW_S    = 4.0           # spectrogram window in seconds
OVERLAP     = 0.95

# ── Download waveform ─────────────────────────────────────────────────────────
print("Downloading waveform from EarthScope...")
client = Client("EARTHSCOPE")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    st = client.get_waveforms(
        network=NETWORK, station=STATION, location="*", channel=CHANNEL,
        starttime=STARTTIME, endtime=STARTTIME + DURATION,
    )
    st.attach_response(client.get_stations(
        network=NETWORK, station=STATION, channel=CHANNEL,
        starttime=STARTTIME, endtime=STARTTIME + DURATION,
        level="response",
    ))

print(f"Got {len(st)} trace(s)")
tr = st[0]
fs = tr.stats.sampling_rate
print(f"Sampling rate: {fs} Hz,  {tr.stats.npts} samples")

# ── Pre-process ───────────────────────────────────────────────────────────────
tr.detrend("demean")
tr.detrend("linear")
tr.remove_response(output="VEL", pre_filt=[0.2, 0.5, 45, 48])
tr.remove_sensitivity()

# ── Compute spectrogram ───────────────────────────────────────────────────────
nperseg  = int(WINDOW_S * fs)
noverlap = int(nperseg * OVERLAP)
f, t, Sxx = scipy_signal.spectrogram(
    tr.data, fs=fs, nperseg=nperseg, noverlap=noverlap, scaling="density"
)

# Subset to whale call frequency band
mask  = (f >= FREQ_MIN) & (f <= FREQ_MAX)
f_sub = f[mask]
S_sub = Sxx[mask, :]

# Convert to dB (relative to minimum — same as original code)
S_db  = 10 * np.log10(S_sub + 1e-30)
S_db -= S_db.min()

# Color limits: percentile-based so calls stand out clearly against noise floor
vmin = np.percentile(S_db, 85)   # clip more background noise to dark
vmax = np.percentile(S_db, 99.5) # peak call power

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(16, 6), facecolor="white")

norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
im   = ax.pcolormesh(t, f_sub, S_db, cmap="viridis", norm=norm, shading="auto")

ax.set_xlim(10, 90)   # first call at ~50 s
ax.set_ylim(13, 22)

# Poster-sized labels
ax.set_xlabel("Time (s)", fontsize=18, labelpad=8)
ax.set_ylabel("Frequency (Hz)", fontsize=18, labelpad=8)
ax.tick_params(axis="both", labelsize=15)
ax.set_title("Example NW Pacific B Call", fontsize=22, fontweight="bold", pad=14)

# Colorbar
cbar = fig.colorbar(im, ax=ax, orientation="vertical", pad=0.02, fraction=0.03)
cbar.set_label("Power (dB, relative)", fontsize=15, labelpad=10)
cbar.ax.tick_params(labelsize=13)

fig.tight_layout()
out = OUT_DIR / "nwp_spectrogram.png"
fig.savefig(out, dpi=300, bbox_inches="tight")
print(f"Figure saved → {out}")
plt.close(fig)

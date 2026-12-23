"""Gaya gambar dan fungsi metrik bersama untuk analisis laporan."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import medfilt

B, O, GR = "#257de0", "#f47230", "#9c9c9c"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "xtick.color": "#666666",
    "ytick.color": "#666666", "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
    "lines.linewidth": 1.6, "font.family": "DejaVu Sans"})


def osc_metrics(delta_deg, dt):
    """Amplitudo osilasi > 1 Hz (FFT, jendela Hann), porsi energi > 1 Hz [%], laju setir rata-rata [deg/s]."""
    x = delta_deg - delta_deg.mean()
    w = np.hanning(len(x)); fs = 1 / np.median(dt)
    f = np.fft.rfftfreq(len(x), 1 / fs)
    amp = 2 * np.abs(np.fft.rfft(x * w)) / w.sum()
    P = np.abs(np.fft.rfft(x)) ** 2
    return amp[f > 1].max(), 100 * P[f > 1].sum() / P[f > 0].sum(), np.mean(np.abs(np.diff(delta_deg)) / dt[1:])


def seg_stats(cte_cm, mask):
    c = cte_cm[mask]
    return np.sqrt(np.mean(c ** 2)), 100 * np.mean(np.abs(c) <= 5)


def plot_run(t, lock, cte, he, delta, segments, out, xlabel, cte_true=None, xlim=None):
    """Gambar 4 panel (CTE, HE, setir, lock) seperti di laporan."""
    fig, ax = plt.subplots(4, 1, figsize=(7.2, 7.6), sharex=True,
                           gridspec_kw=dict(height_ratios=[3, 3, 3, 1]))
    for yy in (20, -20):
        ax[0].axhline(yy, color="#c0392b", lw=0.9, ls="--")
    ax[0].axhline(0, color=GR, lw=0.6)
    ax[0].plot(t[lock], cte[lock], ".", ms=2.2, color=B, alpha=0.35, label="deteksi per frame")
    ax[0].plot(t[lock], medfilt(cte[lock], 5), color=B, lw=1.3, label="median 5 frame")
    if cte_true is not None:
        ax[0].plot(t, cte_true, color=O, lw=1.2, ls=(0, (4, 2)), label="CTE sebenarnya")
    ax[0].set_ylim(-31, 25); ax[0].set_yticks([-20, -10, 0, 10, 20]); ax[0].set_ylabel("CTE [cm]")
    ax[0].text(0.01, 20.6, "batas aman ±20 cm", transform=ax[0].get_yaxis_transform(),
               ha="left", va="bottom", color="#c0392b", fontsize=8.5)
    ax[0].legend(loc="lower left", fontsize=8, frameon=False, ncol=3, markerscale=2.5, borderaxespad=0.1)
    ax[1].plot(t[lock], he[lock], ".", ms=2.5, color=B); ax[1].set_ylabel("HE [°]")
    ax[2].axhline(25, color=GR, lw=0.8, ls="--"); ax[2].axhline(-25, color=GR, lw=0.8, ls="--")
    ax[2].plot(t, delta, color=B); ax[2].set_ylabel("δ terkirim [°]"); ax[2].set_ylim(-30, 30)
    ax[2].text(0.99, 0.95, "saturasi ±25°", transform=ax[2].transAxes, ha="right", va="top",
               color="#666666", fontsize=8.5)
    ax[3].fill_between(t, 0, lock.astype(float), step="post", color=B, alpha=0.85, lw=0)
    ax[3].set_yticks([0, 1]); ax[3].set_yticklabels(["hilang", "ada"]); ax[3].set_ylabel("lock")
    ax[3].grid(False); ax[3].set_xlabel(xlabel)
    for i, (lo, hi, n) in enumerate(segments):
        for x in ax[:3]:
            if i % 2 == 1:
                x.axvspan(lo, hi, color="#000000", alpha=0.045, lw=0)
        ax[0].text((lo + hi) / 2, 1.02, n, transform=ax[0].get_xaxis_transform(), ha="center",
                   va="bottom", fontsize=8.5, color="#444444")
    for x in ax:
        if xlim: x.set_xlim(*xlim)
        else: x.margins(x=0.01)
    fig.align_ylabels(ax); fig.tight_layout()
    fig.savefig(out + ".png", dpi=200); fig.savefig(out + ".pdf")
    plt.close(fig)

"""Gambar 5.2 laporan: respons simulasi dalam format yang sama dengan gambar mobil nyata.

Masukan: CSV per langkah dari results/car/final_sim_rl/episode_caps_s5_seed0.csv
(kolom t, has_lock, cte_m, he_rad, cte_true_m, delta_sent_rad, kappa).
Contoh:
  python gambar_sim_waktu.py results/car/final_sim_rl/episode_caps_s5_seed0.csv --out hasil/sim_waktu_caps_s5
"""
import argparse
import numpy as np
import pandas as pd
from common import seg_stats, plot_run

p = argparse.ArgumentParser()
p.add_argument("csv"); p.add_argument("--out", default="sim_waktu")
a = p.parse_args()

d = pd.read_csv(a.csv)
t = d.t.values; lock = d.has_lock.values == 1
cte = 100 * d.cte_m.values; ctt = 100 * d.cte_true_m.values
he = np.degrees(d.he_rad.values); ds = np.degrees(d.delta_sent_rad.values); k = d.kappa.values


def span(m):
    i = np.flatnonzero(m); return t[i[0]], t[i[-1]]


kl, kr = span(k >= 0.5), span(k <= -0.5)                  # tikungan: |kelengkungan| >= 0,5 1/m
segs = [(0, kl[0], "lurus awal"), (kl[0], kl[1], "tikungan kiri"),
        (kr[0], kr[1], "tikungan kanan"), (kr[1], t[-1], "lurus akhir")]
print("RMS CTE terukur %.2f cm, sebenarnya %.2f cm" % (seg_stats(cte, lock)[0], np.sqrt(np.mean(ctt ** 2))))
for lo, hi, n in segs:
    m = (t >= lo) & (t < hi)
    r, w = seg_stats(cte, lock & m)
    print("%-15s RMS %.1f cm, |CTE|<=5: %.0f%%, CTE sebenarnya %.1f cm" % (n, r, w, np.sqrt(np.mean(ctt[m] ** 2))))
plot_run(t, lock, cte, he, ds, segs, a.out, "waktu sejak mobil mulai [s]", cte_true=ctt, xlim=(-0.27, 26.85))

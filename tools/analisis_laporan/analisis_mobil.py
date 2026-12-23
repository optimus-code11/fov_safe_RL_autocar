"""Analisis log uji mobil nyata (Bab 5 laporan).

Menghitung metrik Tabel 5.2 (kolom mobil nyata), CTE per bagian lintasan (Tabel 5.4),
dan membuat Gambar 5.3 dari log.csv hasil stanley_field.py --controller rl.

Contoh:
  python analisis_mobil.py data_real/car_runs/20261207_125652_rl_k1.0_v0.3_R1_caps_s5/log.csv \
      --out hasil/mobil_caps_s5_r1
Metrik dihitung dari frame mobil aktif (armed=1) sampai mobil berhenti di ujung lintasan
(kecepatan terukur terakhir > 0,02 m/s), karena program masih merekam saat mobil diam.
"""
import argparse, csv, json
import numpy as np
from scipy.signal import medfilt
from common import osc_metrics, seg_stats, plot_run

p = argparse.ArgumentParser()
p.add_argument("log"); p.add_argument("--out", default="mobil_run")
p.add_argument("--seg", default="0,9,14,20",
               help="batas waktu bagian lintasan [s]: lurus awal | tikungan kiri | tikungan kanan | lurus akhir")
a = p.parse_args()

rows = [r for r in csv.DictReader(open(a.log)) if r["armed"] == "1"]
g = lambda k: np.array([float(r[k]) if r[k] != "" else np.nan for r in rows])
t = g("t"); t -= t[0]
vm = g("v_meas_mps")
T = t[np.flatnonzero(vm > 0.02)[-1]]                    # mobil berhenti di ujung lintasan
k = t <= T
t, dt = t[k], g("dt")[k]
lock = (g("has_lock") == 1)[k]
cte = 100 * g("cte_m")[k]; he = np.degrees(g("he_rad")[k]); ds = np.degrees(g("delta_sent_rad")[k])

osc, hf, rate = osc_metrics(ds, dt)
cf = medfilt(cte[lock], 5)
res = dict(durasi_s=T, rms_cte_cm=seg_stats(cte, lock)[0], waktu_cte_le5_pct=seg_stats(cte, lock)[1],
           cte_maks_cm=np.abs(cte[lock]).max(), cte_maks_median5_cm=np.abs(cf).max(),
           rms_he_deg=np.sqrt(np.mean(he[lock] ** 2)), lock_pct=100 * lock.mean(),
           osilasi_1hz_deg=osc, energi_di_atas_1hz_pct=hf, laju_setir_deg_s=rate,
           setir_maks_deg=np.abs(ds).max(), saturasi_pct=100 * np.mean(np.abs(ds) >= 24.9),
           loop_median_ms=1000 * np.median(dt), loop_p95_ms=1000 * np.percentile(dt, 95))
b = [float(x) for x in a.seg.split(",")] + [T + 1e-6]
names = ["lurus awal", "tikungan kiri", "tikungan kanan", "lurus akhir"]
segs = [(b[i], b[i + 1], names[i]) for i in range(4)]
res["segmen"] = {n: dict(zip(["rms_cte_cm", "waktu_cte_le5_pct"],
                 seg_stats(cte, lock & (t >= lo) & (t < hi)))) for lo, hi, n in segs}
json.dump(res, open(a.out + ".json", "w"), indent=1, default=float)
for kk, v in res.items():
    print(kk, v if isinstance(v, dict) else round(v, 2))
plot_run(t, lock, cte, he, ds, segs, a.out, "waktu sejak mobil aktif [s]")

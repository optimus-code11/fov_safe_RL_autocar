# Log uji mobil nyata, 7 Desember 2026 (lintasan R1)

Isi folder ini adalah salinan apa adanya dari `data_real/data/real/car_runs_20261209/logs/`. Arti kolom `log.csv`
dijelaskan di README utama, bagian "Dataset".

Kedua run dijalankan dengan `stanley_field.py --controller rl` (patch PPO-L di `deploy/pi_patch/`), pada kecepatan
perintah 0.3 m/s. Kecepatan nyatanya sekitar 0.11 m/s, karena dibatasi `rpm_min`.

| Folder | Model |
|---|---|
| `20261207_125652_rl_k1.0_v0.3_R1_caps_s5/` | PPO-L CAPS s5 (`deploy/models/policy_car_opt2_caps_s5.npz`), model utama laporan |
| `20261207_125740_rl_k1.0_v0.3_R1_opt_a_s2/` | PPO-L tanpa CAPS (`deploy/models/policy_car_opt_a_s2.npz`), pembanding ablasi |

Setiap folder berisi `log.csv` (satu baris per frame kamera, sekitar 30 Hz) dan `config_used.yaml` (konfigurasi Pi saat
run). Video tidak disertakan.

Angka laporan dari run CAPS s5 dibuat dengan `python tools/analisis_laporan/analisis_mobil.py <folder>/log.csv`:
- RMS CTE 4.72 cm;
- lock 93.1 %;
- loop p95 35 ms.

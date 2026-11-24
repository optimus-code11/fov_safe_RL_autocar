# Optimasi PPO-L vs Stanley k = 1.0 (KAK): CTE dan HE detektor

Target: RMS CTE < Stanley k=1 DAN RMS HE < Stanley k=1 (metrik detektor, sama dengan tabel KAK), lock ≥ Stanley, lulus KAK 100 %, osc maks ≤ 2°. Gagal di kolom terakhir = kriteria yang tidak terpenuhi.

Checkpoint `val_best.pt` dipilih di set VALIDASI (preset car_opt, 60 path, seed 98000+, berpasangan dengan Stanley k = 1: syarat lulus ≥ Stanley & osc maks ≤ 2°, lalu % path CTE<Stanley DAN HE<Stanley, lalu RMS CTE). Varian terpilih menurut validasi: **car_opt_a**.

## 1. Lintasan nyata (sim preset car, 0.11 m/s, tanpa ROI, dengan noise, 10 seed noise)

Stanley: mean ± std atas seed noise. PPO-L: mean ± std atas 3 seed training (tiap seed = rata-rata 10 seed noise).

| Kontroler | RMS CTE [cm] | RMS HE [°] | lock [%] | osc mean (maks) [°] | max \|α\| [°] | δ maks [°] | lulus KAK (seed terburuk) | mengalahkan Stanley k=1? |
|---|---|---|---|---|---|---|---|---|
| Stanley k = 0.8 (KAK) | 4.72 ± 0.08 | 11.54 ± 0.27 | 98.51 ± 0.34 | 0.27 (0.35) | 12.7 ± 0.1 | 13.9 | 100 % | – |
| Stanley k = 1.0 (KAK) | 4.28 ± 0.06 | 12.31 ± 0.21 | 98.42 ± 0.30 | 0.17 (0.22) | 14.7 ± 0.1 | 12.8 | 100 % | – |
| Stanley k = 1.2 (KAK) | 3.90 ± 0.06 | 12.96 ± 0.19 | 98.34 ± 0.16 | 0.13 (0.16) | 16.3 ± 0.1 | 13.2 | 100 % | – |
| PPO-L c3 (lama) | 2.92 ± 0.23 | 14.08 ± 0.49 | 98.53 ± 0.05 | 0.78 (1.23) | 21.4 ± 2.4 | 21.3 | 100 % (100 %) | tidak (HE) |
| **PPO-L car_opt_a** | 3.81 ± 0.23 | 12.14 ± 0.61 | 98.46 ± 0.03 | 2.77 (5.38) | 17.5 ± 3.6 | 21.7 | 93 % (90 %) | tidak (PASS, OSC) |
| &nbsp;&nbsp;`runs/car_opt_a_s1/val_best.pt` | 4.00 | 11.38 | 98.44 | 3.83 (5.14) | 13.8 | 24.3 | 90 % | tidak (PASS, OSC) |
| &nbsp;&nbsp;`runs/car_opt_a_s2/val_best.pt` | 3.49 | 12.17 | 98.44 | 0.74 (0.88) | 16.2 | 15.9 | 100 % | **ya** |
| &nbsp;&nbsp;`runs/car_opt_a_s3/val_best.pt` | 3.94 | 12.87 | 98.51 | 3.75 (5.38) | 22.4 | 25.0 | 90 % | tidak (HE, PASS, OSC) |
| PPO-L car_opt_b | 5.55 ± 0.30 | 11.92 ± 1.41 | 98.55 ± 0.02 | 1.12 (3.53) | 16.7 ± 4.6 | 17.3 | 0 % (0 %) | tidak (CTE, PASS, OSC) |
| &nbsp;&nbsp;`runs/car_opt_b_s1/val_best.pt` | 5.92 | 11.63 | 98.57 | 2.73 (3.53) | 20.7 | 25.0 | 0 % | tidak (CTE, PASS, OSC) |
| &nbsp;&nbsp;`runs/car_opt_b_s2/val_best.pt` | 5.56 | 10.35 | 98.52 | 0.44 (0.56) | 10.4 | 14.5 | 0 % | tidak (CTE, PASS) |
| &nbsp;&nbsp;`runs/car_opt_b_s3/val_best.pt` | 5.19 | 13.77 | 98.57 | 0.19 (0.24) | 19.2 | 12.3 | 0 % | tidak (CTE, HE, PASS) |
| PPO-L car_opt_c | 5.73 ± 0.24 | 11.12 ± 1.11 | 98.52 ± 0.03 | 1.27 (3.49) | 14.5 ± 5.2 | 17.3 | 0 % (0 %) | tidak (CTE, PASS, OSC) |
| &nbsp;&nbsp;`runs/car_opt_c_s1/val_best.pt` | 5.95 | 9.58 | 98.48 | 0.56 (0.67) | 7.7 | 14.6 | 0 % | tidak (CTE, PASS) |
| &nbsp;&nbsp;`runs/car_opt_c_s2/val_best.pt` | 5.85 | 11.65 | 98.55 | 2.98 (3.49) | 20.4 | 25.0 | 0 % | tidak (CTE, PASS, OSC) |
| &nbsp;&nbsp;`runs/car_opt_c_s3/val_best.pt` | 5.39 | 12.12 | 98.52 | 0.27 (0.33) | 15.3 | 12.4 | 0 % | tidak (CTE, PASS) |

Varian: `car_opt_a` = det_clean, w_psi 1 / w_alpha 1 / w_e 2, tanpa cost HE; `car_opt_b` = det_clean, w_psi 0 / w_alpha 0 / w_e 2, cost HE d_he = 1.976; `car_opt_c` = det_clean, w_psi 0 / w_alpha 0 / w_e 2, cost HE d_he = 1.778 (0.9x).

## 2. Set uji 40 path (final_he.test_paths: seed path 600000+, noise 700000+, R_min nyata 0.57–0.90 m, parameter nominal, 0.11 m/s)

Nilai = rata-rata 40 episode; PPO-L mean ± std 3 seed. Pada set ini Stanley sendiri tidak lulus 100 % (path lebih sulit), jadi syarat lulus = ≥ Stanley k=1.

| Kontroler | RMS CTE [cm] | RMS HE [°] | lock [%] | osc mean (maks) [°] | max \|α\| [°] | δ maks [°] | lulus KAK (seed terburuk) | mengalahkan Stanley k=1? |
|---|---|---|---|---|---|---|---|---|
| Stanley k = 0.8 | 6.00 | 16.62 | 98.72 | 0.24 (0.35) | 18.6 | 18.1 | 30 % | – |
| Stanley k = 1.0 | 5.34 | 17.41 | 98.71 | 0.14 (0.20) | 21.0 | 17.6 | 42 % | – |
| Stanley k = 1.2 | 4.82 | 17.96 | 98.68 | 0.14 (0.32) | 22.9 | 18.2 | 57 % | – |
| **PPO-L car_opt_a** | 5.20 ± 0.40 | 17.03 ± 0.42 | 98.71 ± 0.02 | 3.02 (13.57) | 21.1 ± 2.7 | 22.9 | 37 % (20 %) | tidak (LOCK, PASS, OSC) |
| &nbsp;&nbsp;`runs/car_opt_a_s1/val_best.pt` | 5.56 | 16.46 | 98.68 | 4.97 (13.57) | 17.7 | 24.2 | 20 % | tidak (CTE, LOCK, PASS, OSC) |
| &nbsp;&nbsp;`runs/car_opt_a_s2/val_best.pt` | 4.64 | 17.47 | 98.72 | 0.67 (1.16) | 21.2 | 19.5 | 60 % | tidak (HE) |
| &nbsp;&nbsp;`runs/car_opt_a_s3/val_best.pt` | 5.39 | 17.16 | 98.73 | 3.41 (6.62) | 24.4 | 25.0 | 30 % | tidak (CTE, PASS, OSC) |
| PPO-L car_opt_b | 7.11 ± 1.08 | 16.44 ± 1.14 | 98.61 ± 0.12 | 1.05 (3.75) | 21.6 ± 4.6 | 19.7 | 12 % (2 %) | tidak (CTE, LOCK, PASS, OSC) |
| &nbsp;&nbsp;`runs/car_opt_b_s1/val_best.pt` | 8.31 | 16.00 | 98.74 | 2.60 (3.75) | 22.1 | 25.0 | 2 % | tidak (CTE, PASS, OSC) |
| &nbsp;&nbsp;`runs/car_opt_b_s2/val_best.pt` | 7.34 | 15.32 | 98.65 | 0.39 (0.59) | 15.7 | 18.3 | 18 % | tidak (CTE, LOCK, PASS) |
| &nbsp;&nbsp;`runs/car_opt_b_s3/val_best.pt` | 5.69 | 18.01 | 98.44 | 0.17 (0.36) | 26.9 | 15.8 | 15 % | tidak (CTE, HE, LOCK, PASS) |
| PPO-L car_opt_c | 7.62 ± 0.75 | 16.03 ± 1.03 | 98.66 ± 0.04 | 1.18 (4.00) | 19.6 ± 3.8 | 19.9 | 12 % (5 %) | tidak (CTE, LOCK, PASS, OSC) |
| &nbsp;&nbsp;`runs/car_opt_c_s1/val_best.pt` | 8.27 | 14.68 | 98.68 | 0.47 (0.84) | 14.2 | 18.2 | 5 % | tidak (CTE, LOCK, PASS) |
| &nbsp;&nbsp;`runs/car_opt_c_s2/val_best.pt` | 8.01 | 16.23 | 98.70 | 2.80 (4.00) | 22.1 | 25.0 | 5 % | tidak (CTE, LOCK, PASS, OSC) |
| &nbsp;&nbsp;`runs/car_opt_c_s3/val_best.pt` | 6.57 | 17.17 | 98.60 | 0.26 (0.49) | 22.5 | 16.7 | 25 % | tidak (CTE, LOCK, PASS) |


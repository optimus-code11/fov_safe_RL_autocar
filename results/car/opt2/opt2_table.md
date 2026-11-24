# Opt2: kestabilan PPO-L (basis car_opt_a) dengan CAPS / filter orde-1

Target: SEMUA seed osc maks ≤ 2° di lintasan nyata, DAN rata-rata seed: RMS CTE < Stanley k=1, RMS HE < Stanley k=1, lock ≥ Stanley, lulus KAK 100 %. Kolom target per seed = CTE/HE/lock/lulus/osc ≤ 2° untuk seed itu.

Checkpoint `val_best.pt` dipilih dengan aturan validasi yang SAMA dengan car_opt (set validasi car_opt, berpasangan dengan Stanley k = 1, syarat lulus ≥ Stanley & osc maks ≤ 2°, lalu % path CTE<Stanley DAN HE<Stanley, lalu RMS CTE). Varian 5 seed dipilih dari screening 2 seed menurut validasi saja: **t05s05**.

## 0. Screening (validasi, 2 seed; tidak memakai lintasan nyata)

| varian | isi | seed lulus syarat | % path CTE&HE < Stanley | CTE val [cm] | HE val [°] | osc maks val [°] |
|---|---|---|---|---|---|---|
| **t05s05** | CAPS λ_T 0.5, λ_S 0.5 | 2/2 | 42.5 | 4.41 | 13.92 | 0.33 |
| t05s2 | CAPS λ_T 0.5, λ_S 2 | 2/2 | 42.5 | 4.42 | 13.97 | 0.29 |
| t2s05 | CAPS λ_T 2, λ_S 0.5 | 2/2 | 23.3 | 4.30 | 14.22 | 0.28 |
| t2s2 | CAPS λ_T 2, λ_S 2 | 2/2 | 9.2 | 3.49 | 15.35 | 0.22 |
| f03 | filter β 0.3 | 1/2 | 25.8 | 4.31 | 13.79 | 0.63 |
| f05 | filter β 0.5 | 1/2 | 30.0 | 3.95 | 14.10 | 1.59 |

Stanley k = 1 di set validasi: lulus 67 %, CTE 4.55 cm, HE 14.01°.

## 1. Lintasan nyata (sim preset car, 0.11 m/s, dengan noise, 10 seed noise)

| Kontroler | RMS CTE [cm] | RMS HE [°] | lock [%] | osc mean (maks) [°] | max \|α\| [°] | δ maks [°] | lulus KAK (seed terburuk) | target? |
|---|---|---|---|---|---|---|---|---|
| Stanley k = 0.8 (KAK) | 4.72 ± 0.08 | 11.54 ± 0.27 | 98.51 ± 0.34 | 0.27 (0.35) | 12.7 ± 0.1 | 13.9 | 100 % | – |
| Stanley k = 1.0 (KAK) | 4.28 ± 0.06 | 12.31 ± 0.21 | 98.42 ± 0.30 | 0.17 (0.22) | 14.7 ± 0.1 | 12.8 | 100 % | – |
| Stanley k = 1.2 (KAK) | 3.90 ± 0.06 | 12.96 ± 0.19 | 98.34 ± 0.16 | 0.13 (0.16) | 16.3 ± 0.1 | 13.2 | 100 % | – |
| PPO-L car_opt_a (basis car_opt_a (tanpa CAPS/filter), 3 seed) | 3.81 ± 0.23 | 12.14 ± 0.61 | 98.46 ± 0.03 | 2.77 (5.38) | 17.5 ± 3.6 | 21.7 | 93 % (90 %) | tidak (PASS, OSC) |
| &nbsp;&nbsp;`runs/car_opt_a_s1/val_best.pt` | 4.00 | 11.38 | 98.44 | 3.83 (5.14) | 13.8 | 24.3 | 90 % | tidak (PASS, OSC) |
| &nbsp;&nbsp;`runs/car_opt_a_s2/val_best.pt` | 3.49 | 12.17 | 98.44 | 0.74 (0.88) | 16.2 | 15.9 | 100 % | **ya** |
| &nbsp;&nbsp;`runs/car_opt_a_s3/val_best.pt` | 3.94 | 12.87 | 98.51 | 3.75 (5.38) | 22.4 | 25.0 | 90 % | tidak (HE, PASS, OSC) |
| **PPO-L car_opt2_t05s05 (CAPS λ_T 0.5, λ_S 0.5, 5 seed)** | 4.07 ± 0.08 | 12.32 ± 0.26 | 98.48 ± 0.02 | 0.16 (0.25) | 14.5 ± 0.7 | 14.4 | 100 % (100 %) | tidak (HE) |
| &nbsp;&nbsp;`runs/car_opt2_t05s05_s1/val_best.pt` | 3.97 | 12.12 | 98.45 | 0.15 (0.25) | 13.9 | 15.0 | 100 % | **ya** |
| &nbsp;&nbsp;`runs/car_opt2_t05s05_s2/val_best.pt` | 4.05 | 12.21 | 98.48 | 0.16 (0.22) | 14.3 | 14.6 | 100 % | **ya** |
| &nbsp;&nbsp;`runs/car_opt2_t05s05_s3/val_best.pt` | 4.13 | 12.18 | 98.50 | 0.17 (0.23) | 14.0 | 14.1 | 100 % | **ya** |
| &nbsp;&nbsp;`runs/car_opt2_t05s05_s4/val_best.pt` | 4.20 | 12.83 | 98.45 | 0.14 (0.20) | 15.8 | 13.5 | 100 % | tidak (HE) |
| &nbsp;&nbsp;`runs/car_opt2_t05s05_s5/val_best.pt` | 4.02 | 12.27 | 98.51 | 0.17 (0.22) | 14.3 | 14.7 | 100 % | **ya** |
| PPO-L car_opt2_t05s2 (CAPS λ_T 0.5, λ_S 2, 2 seed) | 4.08 ± 0.01 | 12.35 ± 0.14 | 98.52 ± 0.02 | 0.15 (0.24) | 14.3 ± 0.4 | 14.5 | 100 % (100 %) | tidak (HE) |
| &nbsp;&nbsp;`runs/car_opt2_t05s2_s1/val_best.pt` | 4.08 | 12.21 | 98.54 | 0.17 (0.24) | 13.9 | 14.6 | 100 % | **ya** |
| &nbsp;&nbsp;`runs/car_opt2_t05s2_s2/val_best.pt` | 4.07 | 12.50 | 98.50 | 0.14 (0.18) | 14.7 | 14.3 | 100 % | tidak (HE) |
| PPO-L car_opt2_t2s05 (CAPS λ_T 2, λ_S 0.5, 2 seed) | 4.06 ± 0.03 | 12.60 ± 0.06 | 98.50 ± 0.05 | 0.13 (0.21) | 15.3 ± 0.2 | 13.7 | 100 % (100 %) | tidak (HE) |
| &nbsp;&nbsp;`runs/car_opt2_t2s05_s1/val_best.pt` | 4.09 | 12.55 | 98.55 | 0.14 (0.21) | 15.1 | 13.8 | 100 % | tidak (HE) |
| &nbsp;&nbsp;`runs/car_opt2_t2s05_s2/val_best.pt` | 4.03 | 12.66 | 98.44 | 0.13 (0.16) | 15.5 | 13.6 | 100 % | tidak (HE) |
| PPO-L car_opt2_t2s2 (CAPS λ_T 2, λ_S 2, 2 seed) | 3.89 ± 0.00 | 15.02 ± 0.21 | 98.48 ± 0.08 | 0.13 (0.19) | 21.5 ± 0.6 | 14.4 | 100 % (100 %) | tidak (HE) |
| &nbsp;&nbsp;`runs/car_opt2_t2s2_s1/val_best.pt` | 3.89 | 14.81 | 98.41 | 0.12 (0.14) | 21.0 | 13.9 | 100 % | tidak (HE, LOCK) |
| &nbsp;&nbsp;`runs/car_opt2_t2s2_s2/val_best.pt` | 3.89 | 15.22 | 98.56 | 0.14 (0.19) | 22.1 | 14.9 | 100 % | tidak (HE) |
| PPO-L car_opt2_f03 (filter β 0.3, 2 seed) | 3.79 ± 0.35 | 11.94 ± 0.51 | 98.53 ± 0.05 | 0.32 (0.50) | 14.0 ± 2.3 | 14.3 | 100 % (100 %) | **ya** |
| &nbsp;&nbsp;`runs/car_opt2_f03_s1/val_best.pt` | 3.44 | 12.45 | 98.48 | 0.41 (0.50) | 16.3 | 15.3 | 100 % | tidak (HE) |
| &nbsp;&nbsp;`runs/car_opt2_f03_s2/val_best.pt` | 4.14 | 11.43 | 98.58 | 0.22 (0.36) | 11.7 | 13.3 | 100 % | **ya** |
| PPO-L car_opt2_f05 (filter β 0.5, 2 seed) | 3.54 ± 0.25 | 12.39 ± 0.49 | 98.58 ± 0.05 | 0.59 (0.78) | 15.2 ± 1.8 | 14.9 | 100 % (100 %) | tidak (HE) |
| &nbsp;&nbsp;`runs/car_opt2_f05_s1/val_best.pt` | 3.29 | 12.88 | 98.63 | 0.51 (0.65) | 17.0 | 15.3 | 100 % | tidak (HE) |
| &nbsp;&nbsp;`runs/car_opt2_f05_s2/val_best.pt` | 3.78 | 11.90 | 98.53 | 0.67 (0.78) | 13.4 | 14.4 | 100 % | **ya** |

## 2. Set uji 40 path (final_he.test_paths, parameter nominal, 0.11 m/s)

Rata-rata 40 episode per seed; mean ± std antar seed. Stanley sendiri tidak lulus 100 % di set ini, jadi syarat lulus = ≥ Stanley k = 1.

| Kontroler | RMS CTE [cm] | RMS HE [°] | lock [%] | osc mean (maks) [°] | max \|α\| [°] | δ maks [°] | lulus KAK (seed terburuk) | target? |
|---|---|---|---|---|---|---|---|---|
| Stanley k = 0.8 | 6.00 | 16.62 | 98.72 | 0.24 (0.35) | 18.6 | 18.1 | 30 % | – |
| Stanley k = 1.0 | 5.34 | 17.41 | 98.71 | 0.14 (0.20) | 21.0 | 17.6 | 42 % | – |
| Stanley k = 1.2 | 4.82 | 17.96 | 98.68 | 0.14 (0.32) | 22.9 | 18.2 | 57 % | – |
| PPO-L car_opt_a (3 seed) | 5.20 ± 0.40 | 17.03 ± 0.42 | 98.71 ± 0.02 | 3.02 (13.57) | 21.1 ± 2.7 | 22.9 | 37 % (20 %) | tidak (LOCK, PASS, OSC) |
| &nbsp;&nbsp;`runs/car_opt_a_s1/val_best.pt` | 5.56 | 16.46 | 98.68 | 4.97 (13.57) | 17.7 | 24.2 | 20 % | tidak (CTE, LOCK, PASS, OSC) |
| &nbsp;&nbsp;`runs/car_opt_a_s2/val_best.pt` | 4.64 | 17.47 | 98.72 | 0.67 (1.16) | 21.2 | 19.5 | 60 % | tidak (HE) |
| &nbsp;&nbsp;`runs/car_opt_a_s3/val_best.pt` | 5.39 | 17.16 | 98.73 | 3.41 (6.62) | 24.4 | 25.0 | 30 % | tidak (CTE, PASS, OSC) |
| PPO-L car_opt2_t05s05 (5 seed) | 5.25 ± 0.07 | 17.22 ± 0.20 | 98.68 ± 0.02 | 0.15 (0.29) | 20.3 ± 0.8 | 17.7 | 43 % (40 %) | tidak (LOCK) |
| &nbsp;&nbsp;`runs/car_opt2_t05s05_s1/val_best.pt` | 5.24 | 17.11 | 98.68 | 0.14 (0.29) | 19.7 | 17.8 | 42 % | tidak (LOCK) |
| &nbsp;&nbsp;`runs/car_opt2_t05s05_s2/val_best.pt` | 5.28 | 17.16 | 98.65 | 0.15 (0.28) | 20.1 | 17.5 | 45 % | tidak (LOCK) |
| &nbsp;&nbsp;`runs/car_opt2_t05s05_s3/val_best.pt` | 5.36 | 17.04 | 98.71 | 0.16 (0.23) | 19.7 | 17.8 | 40 % | tidak (CTE, LOCK, PASS) |
| &nbsp;&nbsp;`runs/car_opt2_t05s05_s4/val_best.pt` | 5.15 | 17.60 | 98.69 | 0.14 (0.23) | 21.8 | 17.6 | 45 % | tidak (HE, LOCK) |
| &nbsp;&nbsp;`runs/car_opt2_t05s05_s5/val_best.pt` | 5.21 | 17.21 | 98.67 | 0.15 (0.27) | 20.1 | 17.9 | 42 % | tidak (LOCK) |
| PPO-L car_opt2_t05s2 (2 seed) | 5.28 ± 0.04 | 17.20 ± 0.06 | 98.69 ± 0.02 | 0.15 (0.32) | 20.0 ± 0.3 | 17.6 | 43 % (40 %) | tidak (LOCK) |
| &nbsp;&nbsp;`runs/car_opt2_t05s2_s1/val_best.pt` | 5.32 | 17.14 | 98.70 | 0.14 (0.25) | 19.7 | 17.5 | 40 % | tidak (LOCK, PASS) |
| &nbsp;&nbsp;`runs/car_opt2_t05s2_s2/val_best.pt` | 5.24 | 17.26 | 98.67 | 0.16 (0.32) | 20.3 | 17.8 | 45 % | tidak (LOCK) |
| PPO-L car_opt2_t2s05 (2 seed) | 5.10 ± 0.08 | 17.49 ± 0.14 | 98.66 ± 0.00 | 0.12 (0.22) | 21.3 ± 0.5 | 17.5 | 45 % (45 %) | tidak (HE, LOCK) |
| &nbsp;&nbsp;`runs/car_opt2_t2s05_s1/val_best.pt` | 5.18 | 17.36 | 98.66 | 0.13 (0.22) | 20.8 | 17.8 | 45 % | tidak (LOCK) |
| &nbsp;&nbsp;`runs/car_opt2_t2s05_s2/val_best.pt` | 5.02 | 17.63 | 98.66 | 0.12 (0.21) | 21.8 | 17.2 | 45 % | tidak (HE, LOCK) |
| PPO-L car_opt2_t2s2 (2 seed) | 4.02 ± 0.03 | 18.60 ± 0.04 | 98.44 ± 0.02 | 0.13 (0.30) | 28.7 ± 0.5 | 17.4 | 64 % (62 %) | tidak (HE, LOCK) |
| &nbsp;&nbsp;`runs/car_opt2_t2s2_s1/val_best.pt` | 4.05 | 18.55 | 98.43 | 0.12 (0.28) | 28.1 | 17.5 | 62 % | tidak (HE, LOCK) |
| &nbsp;&nbsp;`runs/car_opt2_t2s2_s2/val_best.pt` | 3.99 | 18.64 | 98.46 | 0.14 (0.30) | 29.2 | 17.2 | 65 % | tidak (HE, LOCK) |
| PPO-L car_opt2_f03 (2 seed) | 5.17 ± 0.57 | 16.93 ± 0.55 | 98.68 ± 0.00 | 0.26 (0.59) | 18.7 ± 2.0 | 17.9 | 49 % (32 %) | tidak (LOCK) |
| &nbsp;&nbsp;`runs/car_opt2_f03_s1/val_best.pt` | 4.60 | 17.48 | 98.68 | 0.32 (0.50) | 20.7 | 18.6 | 65 % | tidak (HE, LOCK) |
| &nbsp;&nbsp;`runs/car_opt2_f03_s2/val_best.pt` | 5.74 | 16.39 | 98.68 | 0.21 (0.59) | 16.7 | 17.2 | 32 % | tidak (CTE, LOCK, PASS) |
| PPO-L car_opt2_f05 (2 seed) | 4.76 ± 0.46 | 17.43 ± 0.55 | 98.66 ± 0.02 | 0.49 (1.10) | 20.3 ± 2.0 | 18.7 | 60 % (42 %) | tidak (HE, LOCK) |
| &nbsp;&nbsp;`runs/car_opt2_f05_s1/val_best.pt` | 4.30 | 17.98 | 98.68 | 0.44 (0.77) | 22.3 | 18.9 | 78 % | tidak (HE, LOCK) |
| &nbsp;&nbsp;`runs/car_opt2_f05_s2/val_best.pt` | 5.21 | 16.88 | 98.64 | 0.53 (1.10) | 18.3 | 18.4 | 42 % | tidak (LOCK) |


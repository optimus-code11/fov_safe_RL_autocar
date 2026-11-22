# Tugas akhir: PPO-L vs Stanley KAK, lintasan nyata, tanpa ROI, v_real 0.11 m/s, dengan noise

Stanley: mean ± std atas 10 seed noise. PPO-L: mean ± std atas 3 seed training (tiap seed = rata-rata 10 seed noise; checkpoint `val_best.pt` dipilih di path acak validasi).

| Kontroler | RMS CTE [cm] | CTE maks [cm] | RMS HE [deg] | max \|alpha\| [deg] | lock [%] | osc >1 Hz [deg] | delta maks [deg] | lulus KAK [%] | osc maks [deg] |
|---|---|---|---|---|---|---|---|---|---|
| Stanley k = 0.8 (KAK) | 4.72 ± 0.08 | 14.60 ± 1.54 | 11.54 ± 0.27 | 12.72 ± 0.11 | 98.51 ± 0.34 | 0.27 ± 0.04 | 13.93 ± 2.08 | 100 ± 0 | 0.35 |
| Stanley k = 1.0 (KAK) | 4.28 ± 0.06 | 11.79 ± 0.95 | 12.31 ± 0.21 | 14.68 ± 0.05 | 98.42 ± 0.30 | 0.17 ± 0.03 | 12.83 ± 0.89 | 100 ± 0 | 0.22 |
| Stanley k = 1.2 (KAK) | 3.90 ± 0.06 | 12.70 ± 1.60 | 12.96 ± 0.19 | 16.35 ± 0.07 | 98.34 ± 0.16 | 0.13 ± 0.02 | 13.21 ± 1.26 | 100 ± 0 | 0.16 |
| PPO-L car_final_c1 | 3.09 ± 0.29 | 10.85 ± 0.79 | 13.73 ± 0.78 | 19.88 ± 3.04 | 98.49 ± 0.01 | 0.94 ± 0.33 | 20.12 ± 2.14 | 100 ± 0 | 1.55 |
| PPO-L car_final_c2 | 3.11 ± 0.25 | 11.93 ± 0.85 | 13.44 ± 0.50 | 18.96 ± 2.26 | 98.51 ± 0.02 | 0.91 ± 0.44 | 18.38 ± 2.69 | 100 ± 0 | 1.69 |
| **PPO-L car_final_c3** | 2.92 ± 0.23 | 11.55 ± 0.78 | 14.08 ± 0.49 | 21.44 ± 2.37 | 98.53 ± 0.05 | 0.78 ± 0.14 | 21.33 ± 1.27 | 100 ± 0 | 1.23 |
| PPO-L car_final_c4 | 3.21 ± 0.25 | 12.12 ± 0.59 | 13.44 ± 0.44 | 18.80 ± 1.60 | 98.53 ± 0.02 | 0.94 ± 0.53 | 19.61 ± 1.91 | 100 ± 0 | 2.11 |
| PPO-L car_final_c5 | 3.06 ± 0.23 | 11.55 ± 0.56 | 13.65 ± 0.59 | 19.87 ± 2.51 | 98.46 ± 0.08 | 1.05 ± 0.42 | 19.84 ± 0.66 | 100 ± 0 | 2.02 |
| PPO-L car_final_c6 | 3.32 ± 0.06 | 11.79 ± 0.91 | 12.96 ± 0.46 | 17.58 ± 0.73 | 98.57 ± 0.02 | 0.91 ± 0.54 | 19.51 ± 2.10 | 100 ± 0 | 2.06 |
| PPO-L car_v2abs_feas@last | 3.80 ± 0.09 | 12.46 ± 0.33 | 12.04 ± 0.35 | 14.35 ± 1.12 | 98.52 ± 0.05 | 0.50 ± 0.22 | 15.00 ± 0.67 | 100 ± 0 | 1.21 |

Pembahasan (bukan pembanding utama): Stanley k terbaik di luar KAK (lulus 100 %, RMS CTE terkecil) = **k = 4.0**: RMS CTE [cm] 2.07, CTE maks [cm] 9.82, RMS HE [deg] 15.97, max \|alpha\| [deg] 31.50, lock [%] 98.62, osc >1 Hz [deg] 1.82, delta maks [deg] 24.63, lulus KAK [%] 100.

## Target vs hasil (car_final_c3)

| Target | Hasil | Tercapai |
|---|---|---|
| RMS CTE < ketiga Stanley KAK | 2.92 vs min 3.90 cm | ya |
| RMS HE < ketiga Stanley KAK | 14.08 vs min 11.54 deg | **tidak** |
| lock % >= Stanley KAK (min 0.2 % toleransi) | 98.53 vs maks 98.51 % | ya |
| max \|alpha\| <= Stanley KAK | 21.44 vs 12.72, 14.68, 16.35 deg | **tidak** |
| osilasi < 1.0 deg (semua episode) | maks 1.23 deg | **tidak** |
| lulus KAK 100 % semua seed | seed terburuk 100 % | ya |

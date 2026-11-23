# Set uji baru: konfirmasi pilihan aturan alternatif (data yang belum pernah dipakai)

40 path acak, seed path 600000+ dan seed noise 700000+ (tidak dipakai di training, validasi, maupun diagnostik). R_min nyata per path 0.57–0.90 m (median 0.72), panjang 2.5–3.5 m + lead-in 0.3 m, v_real 0.11 m/s, parameter & noise nominal (sama dengan evaluasi lintasan nyata), tanpa ROI. Nilai = rata-rata 40 episode; PPO-L mean ± std 3 seed training.

Aturan pilihan (validasi saja, dirumuskan setelah diagnostik): lulus_val >= 0.475 & osc_max_val <= 2.0 -> HE_val < 17.78 -> CTE_val. Varian terpilih: **car_he_a2**.

Mendominasi Stanley k = 1.0 = RMS CTE < 5.34 DAN RMS HE < 17.41 DAN lulus ≥ 42 % DAN lock ≥ 98.71 %.

| Kontroler | RMS CTE [cm] | CTE maks [cm] | RMS HE [°] | max \|α\| [°] | lock [%] | osc mean (maks) [°] | δ maks [°] | lulus | mendominasi k=1 |
|---|---|---|---|---|---|---|---|---|---|
| Stanley k = 0.8 | 6.00 | 16.0 | 16.62 | 18.6 | 98.72 | 0.24 (0.35) | 18.1 | 30 % | – |
| Stanley k = 1.0 | 5.34 | 14.7 | 17.41 | 21.0 | 98.71 | 0.14 (0.20) | 17.6 | 42 % | – |
| Stanley k = 1.2 | 4.82 | 13.1 | 17.96 | 22.9 | 98.68 | 0.14 (0.32) | 18.2 | 57 % | – |
| PPO-L c3 (mean 3 seed) | 3.59 ± 0.38 | 12.0 ± 0.8 | 18.81 ± 0.45 | 25.2 ± 1.5 | 98.67 ± 0.03 | 0.71 (1.32) | 22.7 | 96 % | tidak |
| &nbsp;&nbsp;runs/car_final_c3_s1/val_best.pt | 4.10 | 12.7 | 18.17 | 23.0 | 98.68 | 0.53 (1.01) | 21.5 | 88 % | tidak |
| &nbsp;&nbsp;runs/car_final_c3_s2/val_best.pt | 3.21 | 10.9 | 19.12 | 26.2 | 98.70 | 0.87 (1.32) | 23.5 | 100 % | tidak |
| &nbsp;&nbsp;runs/car_final_c3_s3/val_best.pt | 3.44 | 12.4 | 19.15 | 26.3 | 98.63 | 0.72 (1.08) | 23.1 | 100 % | tidak |
| **PPO-L car_he_a2 (mean 3 seed)** | 4.68 ± 0.69 | 13.7 ± 1.1 | 17.51 ± 0.84 | 22.6 ± 5.4 | 98.68 ± 0.03 | 1.07 (3.99) | 20.0 | 61 % | **tidak** |
| &nbsp;&nbsp;runs/car_he_a2_s1/val_alt.pt | 5.18 | 14.3 | 17.03 | 19.1 | 98.70 | 0.15 (0.31) | 17.1 | 42 % | tidak |
| &nbsp;&nbsp;runs/car_he_a2_s2/val_alt.pt | 5.14 | 14.7 | 16.80 | 18.4 | 98.71 | 0.50 (0.89) | 18.0 | 42 % | tidak |
| &nbsp;&nbsp;runs/car_he_a2_s3/val_alt.pt | 3.70 | 12.2 | 18.69 | 30.2 | 98.63 | 2.55 (3.99) | 25.0 | 98 % | tidak |

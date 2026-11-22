# Training ulang untuk dominasi atas Stanley k = 1.0 (lintasan nyata, 0.11 m/s, tanpa ROI, dengan noise)

Preset `car_he`: R_min nyata per path 60 % di 0.5–0.8 m, 38 % di 0.8–1.5 m (lainnya = car_final). Basis c3 (w_dact 100). Checkpoint dipilih di set validasi path acak car_he (seed 96000+, 40 episode): lulus KAK, lalu HE_val < HE_val(Stanley k=1) = 17.78°, lalu CTE_val terkecil. Lintasan nyata: 10 seed noise; mean ± std 3 seed training.

**Mendominasi k = 1.0** = RMS CTE < 4.28 cm DAN RMS HE < 12.31° DAN lock ≥ 98.42 % DAN lulus KAK 100 % semua seed.

| Kontroler | w_psi / w_alpha / w_e | val: lulus / HE / CTE | RMS CTE [cm] | RMS HE [°] | max \|α\| [°] | lock [%] | osc mean (maks) [°] | δ maks [°] | lulus KAK (seed terburuk) | ΔCTE vs c3 [cm] | mendominasi k=1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Stanley k = 1.0 | – | – | 4.28 ± 0.06 | 12.31 ± 0.21 | 14.7 | 98.42 | 0.17 (0.22) | 12.8 | 100 % | – | – |
| PPO-L c3 (lama) | 1 / 1 / 2 | – | 2.92 ± 0.23 | 14.08 ± 0.49 | 21.4 | 98.53 | 0.78 (1.23) | 21.3 | 100 % (100 %) | 0 | tidak |
| PPO-L car_he_a1 | 2 / 2 / 2.0 | 68 % / 18.40 / 3.83 | 3.33 ± 0.20 | 14.43 ± 0.73 | 21.3 | 98.49 | 0.37 (0.94) | 15.8 | 100 % (100 %) | +0.40 | tidak (per seed: 0/3) |
| PPO-L car_he_a2 | 3 / 4 / 2.0 | 64 % / 18.43 / 4.39 | 3.16 ± 0.21 | 12.92 ± 0.67 | 20.9 | 98.52 | 1.31 (2.94) | 19.0 | 100 % (100 %) | +0.23 | tidak (per seed: 0/3) |
| PPO-L car_he_a3 | 4 / 6 / 2.0 | 68 % / 18.17 / 4.16 | 3.25 ± 0.07 | 13.29 ± 0.91 | 18.9 | 98.49 | 0.69 (1.53) | 16.3 | 100 % (100 %) | +0.33 | tidak (per seed: 0/3) |
| PPO-L car_he_b1 | 2 / 2 / 1.5 | 59 % / 18.36 / 4.63 | 3.42 ± 0.17 | 13.16 ± 0.83 | 20.7 | 98.45 | 2.11 (5.56) | 18.9 | 97 % (90 %) | +0.50 | tidak (per seed: 0/3) |
| PPO-L car_he_b2 | 3 / 4 / 1.5 | 61 % / 18.21 / 3.83 | 3.54 ± 0.25 | 14.92 ± 1.62 | 22.9 | 98.41 | 0.74 (2.13) | 17.4 | 100 % (100 %) | +0.62 | tidak (per seed: 0/3) |
| PPO-L car_he_b3 | 4 / 6 / 1.5 | 63 % / 18.73 / 4.43 | 3.30 ± 0.21 | 13.63 ± 0.54 | 23.7 | 98.60 | 2.19 (5.27) | 22.1 | 97 % (90 %) | +0.37 | tidak (per seed: 0/3) |

Validasi (`val_refs.json`): HE_val Stanley k = 1.0 = 17.78°.

**Varian yang mendominasi Stanley k = 1.0 (mean 3 seed): TIDAK ADA.**

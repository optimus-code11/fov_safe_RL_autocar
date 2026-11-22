# Pemilihan ulang checkpoint berbobot HE (tanpa training ulang)

Skor validasi = RMS_CTE/3 cm + w * RMS_HE/10 deg (lebih kecil lebih baik), syarat lulus KAK (pass rate validasi tertinggi per seed). Data validasi = path acak car_final (seed 95000+, 40 episode per checkpoint), BUKAN lintasan nyata. Lalu evaluasi di lintasan nyata 0.11 m/s, 10 seed noise; mean ± std 3 seed training.

Mendominasi Stanley k = 1.0: RMS CTE < 4.28 cm DAN RMS HE < 12.31 deg DAN lock >= 98.42 % DAN lulus KAK 100 % semua seed. **Tebal** = varian terbaik menurut skor validasi untuk w itu.

| w | varian | val: lulus / skor / HE | RMS CTE [cm] | RMS HE [deg] | max \|alpha\| [deg] | lock [%] | osc mean (maks) [deg] | lulus KAK (seed terburuk) | mendominasi k=1.0 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | car_final_c1 | 98 % / 2.06 / 12.13 | 3.02 ± 0.27 | 14.30 ± 1.07 | 22.2 | 98.51 | 1.17 (2.07) | 100 % (100 %) | tidak |
| 1 | car_final_c2 | 98 % / 2.06 / 11.86 | 2.94 ± 0.14 | 13.50 ± 0.36 | 21.0 | 98.51 | 1.85 (4.04) | 100 % (100 %) | tidak |
| 1 | **car_final_c3** | 99 % / 2.00 / 12.33 | 2.78 ± 0.21 | 14.65 ± 0.16 | 23.9 | 98.52 | 0.95 (1.57) | 100 % (100 %) | tidak |
| 1 | car_final_c4 | 98 % / 2.04 / 11.92 | 2.91 ± 0.11 | 13.68 ± 0.24 | 21.1 | 98.51 | 1.56 (2.44) | 100 % (100 %) | tidak |
| 1 | car_final_c5 | 98 % / 2.05 / 11.95 | 2.98 ± 0.16 | 13.79 ± 0.48 | 20.7 | 98.51 | 1.16 (2.02) | 100 % (100 %) | tidak |
| 1 | car_final_c6 | 98 % / 2.12 / 11.64 | 3.14 ± 0.07 | 12.95 ± 0.17 | 19.3 | 98.56 | 2.04 (2.88) | 100 % (100 %) | tidak |
| 2 | car_final_c1 | 98 % / 3.27 / 11.89 | 3.10 ± 0.30 | 13.76 ± 0.75 | 20.0 | 98.50 | 1.11 (2.07) | 100 % (100 %) | tidak |
| 2 | car_final_c2 | 98 % / 3.25 / 11.86 | 2.94 ± 0.14 | 13.50 ± 0.36 | 21.0 | 98.51 | 1.85 (4.04) | 100 % (100 %) | tidak |
| 2 | **car_final_c3** | 99 % / 3.22 / 12.26 | 2.79 ± 0.21 | 14.53 ± 0.07 | 23.4 | 98.50 | 0.91 (1.57) | 100 % (100 %) | tidak |
| 2 | car_final_c4 | 98 % / 3.23 / 11.86 | 2.91 ± 0.10 | 13.55 ± 0.05 | 20.7 | 98.52 | 1.71 (2.44) | 100 % (100 %) | tidak |
| 2 | car_final_c5 | 98 % / 3.25 / 11.95 | 2.98 ± 0.16 | 13.79 ± 0.48 | 20.7 | 98.51 | 1.16 (2.02) | 100 % (100 %) | tidak |
| 2 | car_final_c6 | 98 % / 3.28 / 11.64 | 3.14 ± 0.07 | 12.95 ± 0.17 | 19.3 | 98.56 | 2.04 (2.88) | 100 % (100 %) | tidak |
| 3 | car_final_c1 | 98 % / 4.46 / 11.89 | 3.10 ± 0.30 | 13.76 ± 0.75 | 20.0 | 98.50 | 1.11 (2.07) | 100 % (100 %) | tidak |
| 3 | car_final_c2 | 98 % / 4.43 / 11.72 | 3.09 ± 0.15 | 13.21 ± 0.33 | 19.1 | 98.52 | 1.66 (3.86) | 100 % (100 %) | tidak |
| 3 | **car_final_c3** | 99 % / 4.43 / 12.00 | 2.91 ± 0.12 | 13.96 ± 0.39 | 21.3 | 98.49 | 0.95 (1.47) | 100 % (100 %) | tidak |
| 3 | car_final_c4 | 98 % / 4.42 / 11.86 | 2.91 ± 0.10 | 13.55 ± 0.05 | 20.7 | 98.52 | 1.71 (2.44) | 100 % (100 %) | tidak |
| 3 | car_final_c5 | 98 % / 4.44 / 11.95 | 2.98 ± 0.16 | 13.79 ± 0.48 | 20.7 | 98.51 | 1.16 (2.02) | 100 % (100 %) | tidak |
| 3 | car_final_c6 | 98 % / 4.45 / 11.64 | 3.14 ± 0.07 | 12.95 ± 0.17 | 19.3 | 98.56 | 2.04 (2.88) | 100 % (100 %) | tidak |

Stanley k = 1.0: RMS CTE 4.28, RMS HE 12.31, max |alpha| 14.7, lock 98.42 %, osc 0.17 (0.22), lulus 100 %.

Checkpoint terpilih:

- w = 1 (car_final_c3): `runs/car_final_c3_s1/ckpt_0375.pt` (CTE 2.96 / HE 14.47 / osc maks 1.05), `runs/car_final_c3_s2/ckpt_0250.pt` (CTE 2.49 / HE 14.64 / osc maks 1.57), `runs/car_final_c3_s3/ckpt_0375.pt` (CTE 2.90 / HE 14.85 / osc maks 1.27)
- w = 2 (car_final_c3): `runs/car_final_c3_s1/ckpt_0375.pt` (CTE 2.96 / HE 14.47 / osc maks 1.05), `runs/car_final_c3_s2/ckpt_0250.pt` (CTE 2.49 / HE 14.64 / osc maks 1.57), `runs/car_final_c3_s3/ckpt_0400.pt` (CTE 2.91 / HE 14.49 / osc maks 0.95)
- w = 3 (car_final_c3): `runs/car_final_c3_s1/ckpt_0450.pt` (CTE 3.05 / HE 13.57 / osc maks 1.12), `runs/car_final_c3_s2/ckpt_0300.pt` (CTE 2.77 / HE 13.81 / osc maks 1.47), `runs/car_final_c3_s3/ckpt_0400.pt` (CTE 2.91 / HE 14.49 / osc maks 0.95)

# Distribusi path preset `car_opt` (training & validasi)

Campuran 50 % S-curve (lead-in 0.3 m, lurus 0.2–0.5 m → busur R 0.8–1.2 m → busur berlawanan R 0.5–0.8 m → lurus 0.5–0.9 m, arah acak, panjang 2.5–3.5 m, belok per busur ≤ 150°) + 50 % path acak car_final (R_min ditarik U(0.5, 1.5) m, panjang 2.5–4 m). R_min NYATA = 1/max|κ| setelah perataan 0.15 m. Training: 600 path contoh (seed laporan 4242); validasi: 60 path (seed 98000+).

## train

| jenis | n | R_min min / median / maks [m] | panjang (termasuk lead-in) [m] |
|---|---|---|---|
| scurve | 299 | 0.50 / 0.63 / 0.80 | 2.80–3.79 |
| random | 301 | 0.51 / 1.14 / inf | 2.80–4.29 |
| semua | 600 | 0.50 / 0.76 / inf | 2.80–4.29 |

| R_min [m] | 0–0.5 | 0.5–0.6 | 0.6–0.7 | 0.7–0.8 | 0.8–1 | 1–1.2 | 1.2–1.5 | 1.5–inf |
|---|---|---|---|---|---|---|---|---|
| % path | 0 | 20 | 18 | 20 | 10 | 10 | 11 | 11 |

## val

| jenis | n | R_min min / median / maks [m] | panjang (termasuk lead-in) [m] |
|---|---|---|---|
| scurve | 24 | 0.50 / 0.59 / 0.75 | 2.80–3.80 |
| random | 36 | 0.55 / 1.20 / 1.97 | 2.81–4.29 |
| semua | 60 | 0.50 / 0.75 / 1.97 | 2.80–4.29 |

| R_min [m] | 0–0.5 | 0.5–0.6 | 0.6–0.7 | 0.7–0.8 | 0.8–1 | 1–1.2 | 1.2–1.5 | 1.5–inf |
|---|---|---|---|---|---|---|---|---|
| % path | 0 | 28 | 12 | 13 | 10 | 8 | 18 | 10 |


# Audit asumsi gain servo (tanpa training ulang)

Model aktuator simulator: sudut roda = g_L·δ (δ > 0, kiri) / g_R·δ (δ < 0, kanan) + offset, setelah RateLimiter, saturasi 25° dan delay. Asumsi sekarang (A) memakai g_R = 3·g_L, sesuai rasio µs/° config Pi (6.0/2.0). Rasio ini **belum diverifikasi fisik**.

## a. Fit ulang log run identifikasi (`python validate_car.py --stage servo`, `audit_servo/fit_servo.json`)

Lintasan `photo@0.003`, Nelder-Mead sama dengan tahap A validasi (parameter bebas: gain + s_off + c_v). J = Δδ/1° + ΔCTE/1 cm + ΔHE/3° + |Δ jarak berhenti|/5 cm. ΔCTE, ΔHE, Δδ = RMS beda sinyal sim vs log (dihaluskan, fungsi jarak tempuh).
Log nyata: RMS CTE 5.10 cm, RMS HE 13.63°, δ terkirim maks 19.0°.

| hipotesis | d | J | ΔCTE [cm] | ΔHE [°] | Δδ [°] | g_L | g_R | sim RMS CTE / HE | roda pada δ = +25° / −25° |
|---|---|---|---|---|---|---|---|---|---|
| A: g_R = 3 g_L | 1 | 6.17 | 2.31 | 3.56 | 2.67 | 0.553 | 1.658 | 4.33 / 12.36 | +13.8° / −41.4° |
| A: g_R = 3 g_L | 2 | 6.15 | 2.30 | 3.58 | 2.65 | 0.554 | 1.662 | 4.32 / 12.36 | +13.8° / −41.5° |
| A: g_R = 3 g_L | 3 | 6.28 | 2.19 | 3.60 | 2.90 | 0.565 | 1.694 | 4.27 / 12.19 | +14.1° / −42.3° |
| B: simetris g | 1 | 8.40 | 2.83 | 3.69 | 4.34 | 1.019 | 1.019 | 4.04 / 11.37 | +25.5° / −25.5° |
| B: simetris g | 2 | 8.36 | 2.88 | 3.58 | 4.28 | 0.916 | 0.916 | 3.96 / 11.68 | +22.9° / −22.9° |
| B: simetris g | 3 | 8.35 | 2.88 | 3.59 | 4.27 | 0.916 | 0.916 | 3.94 / 11.68 | +22.9° / −22.9° |
| C: g_L, g_R bebas | 1 | 6.08 | 1.99 | 3.82 | 2.81 | 0.516 | 3.999 | 4.60 / 12.16 | +12.9° / −100.0° |
| C: g_L, g_R bebas | 2 | 6.12 | 2.10 | 3.66 | 2.79 | 0.533 | 2.257 | 4.42 / 12.21 | +13.3° / −56.4° |
| C: g_L, g_R bebas | 3 | 5.88 | 2.19 | 3.93 | 2.38 | 0.511 | 3.997 | 4.64 / 12.37 | +12.8° / −99.9° |

## b. Kontroler di lintasan nyata di bawah tiap hipotesis (gain d = 2, 0.11 m/s, 10 seed noise)

Skenario: nominal; **bias** = bias pengukuran log (+0.011 m, −2.8°) dengan pose awal tanpa offset statis; **off±2** = offset sudut roda ±2°. CAPS = car_opt2_t05s05, mean ± std 5 seed (osc maks = maks semua seed & seed noise). Kolom terakhir untuk CAPS: CTE ≤ Stanley / HE setara-atau-lebih-baik (≤ Stanley + 0.2°, ~std seed noise Stanley) / lulus 100 % semua seed / osc maks ≤ 2°.

### Hipotesis A: g_R = 3 g_L (g_L 0.554, g_R 1.662)

| skenario | kontroler | RMS CTE [cm] | RMS HE [°] | lock [%] | osc maks [°] | δ maks [°] | lulus | CAPS: CTE / HE / lulus / osc |
|---|---|---|---|---|---|---|---|---|
| nominal | Stanley k = 1.0 | 4.28 | 12.29 | 98.46 | 0.22 | 12.8 | 100 % | |
| nominal | PPO-L CAPS (5 seed) | 4.07 ± 0.08 | 12.32 ± 0.26 | 98.48 | 0.25 | 14.4 | 100 % (min 100 %) | ya / ya / ya / ya |
| nominal | PPO-L opt_a_s2 | 3.49 | 12.17 | 98.44 | 0.88 | 15.9 | 100 % | |
| nominal | PPO-L c3_s1 | 3.21 | 13.39 | 98.61 | 0.76 | 20.1 | 100 % | |
| bias | Stanley k = 1.0 | 4.69 | 12.64 | 98.41 | 0.21 | 13.3 | 100 % | |
| bias | PPO-L CAPS (5 seed) | 4.34 ± 0.11 | 12.74 ± 0.21 | 98.49 | 0.29 | 14.1 | 100 % (min 100 %) | ya / ya / ya / ya |
| bias | PPO-L opt_a_s2 | 3.57 | 12.50 | 98.50 | 0.99 | 15.4 | 100 % | |
| bias | PPO-L c3_s1 | 3.34 | 13.73 | 98.37 | 0.67 | 18.8 | 100 % | |
| off+2 | Stanley k = 1.0 | 4.25 | 11.62 | 98.51 | 0.22 | 9.9 | 100 % | |
| off+2 | PPO-L CAPS (5 seed) | 4.07 ± 0.04 | 11.78 ± 0.16 | 98.47 | 0.24 | 10.2 | 100 % (min 100 %) | ya / ya / ya / ya |
| off+2 | PPO-L opt_a_s2 | 3.49 | 11.97 | 98.56 | 1.29 | 13.6 | 100 % | |
| off+2 | PPO-L c3_s1 | 3.22 | 13.06 | 98.51 | 0.91 | 14.0 | 100 % | |
| off-2 | Stanley k = 1.0 | 4.57 | 12.93 | 98.62 | 0.24 | 17.7 | 100 % | |
| off-2 | PPO-L CAPS (5 seed) | 4.29 ± 0.18 | 12.88 ± 0.26 | 98.49 | 0.20 | 17.3 | 100 % (min 100 %) | ya / ya / ya / ya |
| off-2 | PPO-L opt_a_s2 | 3.51 | 12.63 | 98.58 | 0.73 | 18.9 | 100 % | |
| off-2 | PPO-L c3_s1 | 3.27 | 13.57 | 98.55 | 0.67 | 20.5 | 100 % | |

### Hipotesis B: simetris g (g_L 0.916, g_R 0.916)

| skenario | kontroler | RMS CTE [cm] | RMS HE [°] | lock [%] | osc maks [°] | δ maks [°] | lulus | CAPS: CTE / HE / lulus / osc |
|---|---|---|---|---|---|---|---|---|
| nominal | Stanley k = 1.0 | 4.00 | 11.88 | 98.41 | 0.27 | 11.3 | 100 % | |
| nominal | PPO-L CAPS (5 seed) | 3.90 ± 0.04 | 11.94 ± 0.21 | 98.57 | 0.23 | 11.0 | 100 % (min 100 %) | ya / ya / ya / ya |
| nominal | PPO-L opt_a_s2 | 3.47 | 12.00 | 98.37 | 0.93 | 13.3 | 100 % | |
| nominal | PPO-L c3_s1 | 3.10 | 13.09 | 98.51 | 0.76 | 14.6 | 100 % | |
| bias | Stanley k = 1.0 | 4.17 | 12.13 | 98.54 | 0.20 | 10.2 | 100 % | |
| bias | PPO-L CAPS (5 seed) | 3.99 ± 0.04 | 12.31 ± 0.18 | 98.47 | 0.26 | 11.1 | 100 % (min 100 %) | ya / ya / ya / ya |
| bias | PPO-L opt_a_s2 | 3.59 | 12.57 | 98.42 | 1.00 | 12.6 | 100 % | |
| bias | PPO-L c3_s1 | 3.14 | 13.40 | 98.42 | 0.83 | 15.5 | 100 % | |
| off+2 | Stanley k = 1.0 | 4.03 | 11.70 | 98.49 | 0.19 | 12.4 | 100 % | |
| off+2 | PPO-L CAPS (5 seed) | 3.89 ± 0.04 | 11.80 ± 0.18 | 98.49 | 0.27 | 12.5 | 100 % (min 100 %) | ya / ya / ya / ya |
| off+2 | PPO-L opt_a_s2 | 3.48 | 12.12 | 98.54 | 0.94 | 14.0 | 100 % | |
| off+2 | PPO-L c3_s1 | 3.12 | 13.12 | 98.47 | 0.72 | 17.2 | 100 % | |
| off-2 | Stanley k = 1.0 | 4.11 | 11.81 | 98.35 | 0.23 | 11.2 | 100 % | |
| off-2 | PPO-L CAPS (5 seed) | 4.00 ± 0.05 | 11.98 ± 0.26 | 98.46 | 0.24 | 11.5 | 100 % (min 100 %) | ya / ya / ya / ya |
| off-2 | PPO-L opt_a_s2 | 3.50 | 12.11 | 98.39 | 0.90 | 12.7 | 100 % | |
| off-2 | PPO-L c3_s1 | 3.18 | 13.24 | 98.44 | 0.76 | 15.7 | 100 % | |

### Hipotesis C: g_L, g_R bebas (g_L 0.533, g_R 2.257)

| skenario | kontroler | RMS CTE [cm] | RMS HE [°] | lock [%] | osc maks [°] | δ maks [°] | lulus | CAPS: CTE / HE / lulus / osc |
|---|---|---|---|---|---|---|---|---|
| nominal | Stanley k = 1.0 | 4.42 | 12.36 | 98.47 | 0.21 | 13.7 | 100 % | |
| nominal | PPO-L CAPS (5 seed) | 4.21 ± 0.09 | 12.35 ± 0.21 | 98.51 | 0.26 | 14.9 | 100 % (min 100 %) | ya / ya / ya / ya |
| nominal | PPO-L opt_a_s2 | 3.55 | 12.31 | 98.51 | 1.37 | 16.4 | 100 % | |
| nominal | PPO-L c3_s1 | 3.28 | 13.39 | 98.45 | 0.69 | 20.4 | 100 % | |
| bias | Stanley k = 1.0 | 4.85 | 12.60 | 98.49 | 0.20 | 13.2 | 90 % | |
| bias | PPO-L CAPS (5 seed) | 4.44 ± 0.12 | 12.67 ± 0.21 | 98.47 | 0.29 | 14.5 | 100 % (min 100 %) | ya / ya / ya / ya |
| bias | PPO-L opt_a_s2 | 3.64 | 12.63 | 98.48 | 1.14 | 16.6 | 100 % | |
| bias | PPO-L c3_s1 | 3.44 | 13.77 | 98.44 | 0.72 | 19.7 | 100 % | |
| off+2 | Stanley k = 1.0 | 4.39 | 11.49 | 98.21 | 0.27 | 10.0 | 100 % | |
| off+2 | PPO-L CAPS (5 seed) | 4.20 ± 0.06 | 11.74 ± 0.11 | 98.42 | 0.30 | 10.2 | 100 % (min 100 %) | ya / **tidak** / ya / ya |
| off+2 | PPO-L opt_a_s2 | 3.56 | 12.09 | 98.51 | 1.21 | 17.1 | 100 % | |
| off+2 | PPO-L c3_s1 | 3.32 | 13.15 | 98.57 | 0.95 | 15.2 | 100 % | |
| off-2 | Stanley k = 1.0 | 4.72 | 13.07 | 98.52 | 0.20 | 18.1 | 100 % | |
| off-2 | PPO-L CAPS (5 seed) | 4.37 ± 0.22 | 12.88 ± 0.34 | 98.50 | 0.22 | 17.8 | 100 % (min 100 %) | ya / ya / ya / ya |
| off-2 | PPO-L opt_a_s2 | 3.46 | 12.42 | 98.51 | 1.13 | 19.9 | 100 % | |
| off-2 | PPO-L c3_s1 | 3.36 | 13.69 | 98.44 | 0.71 | 22.3 | 100 % | |


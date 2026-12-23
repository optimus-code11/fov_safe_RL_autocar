# Audit asumsi gain servo (tanpa training ulang)

Simulator memodelkan sudut roda = g_L·δ (δ > 0, kiri) / g_R·δ (δ < 0, kanan) + offset, setelah RateLimiter, saturasi 25°, dan
delay. Asumsi yang dipakai selama ini (**A**) adalah g_R = 3·g_L, mengikuti rasio µs/° di config Pi (6.0 / 2.0). Rasio ini belum
diverifikasi fisik. Audit ini menguji apakah kesimpulan "PPO-L CAPS ≤ Stanley k = 1" bergantung pada asumsi tersebut.

Detail tabel: `audit_servo/report_tables.md`. Data: `audit_servo/fit_servo.json`, `audit_servo/eval.json`, `audit_servo/summary.json`.
Perintah: `python validate_car.py --stage servo`, `python audit_servo.py eval`, `python audit_servo.py report`.

## a. Fit ulang log run identifikasi

Lintasan `photo@0.003`, Nelder-Mead yang sama dengan validasi (bebas: gain, s_off, c_v), d = 1/2/3.
J = Δδ/1° + ΔCTE/1 cm + ΔHE/3° + |Δ jarak berhenti|/5 cm. Δ = RMS beda sinyal sim vs log (dihaluskan, fungsi jarak tempuh).
Log nyata: RMS CTE 5.10 cm, RMS HE 13.63°, δ terkirim maks 19.0°.

| hipotesis (d = 2) | J | ΔCTE [cm] | ΔHE [°] | Δδ [°] | g_L | g_R | sim RMS CTE / HE | sudut roda pada δ = +25° / −25° |
|---|---|---|---|---|---|---|---|---|
| A: g_R = 3 g_L | **6.15** | 2.30 | 3.58 | 2.65 | 0.554 | 1.662 | 4.32 / 12.36 | +13.8° / −41.5° |
| B: simetris | 8.36 | 2.88 | 3.57 | 4.28 | 0.916 | 0.916 | 3.96 / 11.68 | +22.9° / −22.9° |
| C: bebas | 6.12 | 2.10 | 3.66 | 2.79 | 0.533 | 2.257 | 4.42 / 12.21 | +13.3° / −56.4° |

(d = 1 / 3: A 6.17 / 6.28; B 8.40 / 8.35; C 6.08 / 5.88, tetapi g_R C mentok di batas 4.0 → roda −100° pada −25°.)

- **B (simetris) jelas lebih buruk** (J +2.2, terutama Δδ 4.3° vs 2.7°). Log lebih cocok dengan servo yang asimetris: belok kiri
  lemah (g_L ≈ 0.55), belok kanan kuat.
- **C tidak memperbaiki fit secara berarti** (J 6.12 vs 6.15 di d = 2), dan g_R **tidak teridentifikasi**: 2.26 di d = 2, mentok
  4.0 di d = 1/3. Sebabnya, perintah ke kanan di log kecil (δ maks 19° dan sebagian besar ke kiri), sehingga gain kanan hanya
  terlihat pada sudut kecil.
- Sudut roda pada −25° (41.5° di A, 56° di C) adalah **ekstrapolasi** linier. Servo fisik pasti jenuh lebih dulu, dan model tidak
  punya batas sudut roda fisik. Untuk lintasan ini δ kanan jarang > 15°, jadi efeknya terbatas, tetapi angka ini jangan dibaca
  sebagai sudut roda nyata.
- Kesimpulan: A tetap hipotesis terbaik yang teridentifikasi. Rasio 3 tidak dibuktikan oleh data, hanya konsisten dengannya.
  **Uji lingkaran setir penuh kiri/kanan di mobil tetap perlu.**

## b. Kontroler di lintasan nyata di bawah tiap hipotesis (0.11 m/s, 10 seed noise, gain d = 2)

Skenario:
- **nominal**
- **bias** = bias pengukuran log (+0.011 m, −2.8°), dengan pose awal tanpa offset statis
- **off±2** = offset sudut roda ±2°

CAPS = `car_opt2_t05s05`, mean 5 seed. Kriteria CAPS:
- CTE ≤ Stanley
- HE setara atau lebih baik, yaitu ≤ Stanley + 0.2° (≈ std seed noise Stanley)
- lulus KAK 100 % di semua seed
- osc maks ≤ 2°

| hipotesis | skenario | Stanley CTE / HE | CAPS CTE / HE | CAPS osc maks | CAPS lulus (seed terburuk) | semua kriteria |
|---|---|---|---|---|---|---|
| A | nominal | 4.28 / 12.29 | 4.07 / 12.32 | 0.25 | 100 % | ya |
| A | bias | 4.69 / 12.64 | 4.34 / 12.74 | 0.29 | 100 % | ya |
| A | off+2 | 4.25 / 11.62 | 4.07 / 11.78 | 0.24 | 100 % | ya |
| A | off−2 | 4.57 / 12.93 | 4.29 / 12.88 | 0.20 | 100 % | ya |
| B | nominal | 4.00 / 11.88 | 3.90 / 11.94 | 0.23 | 100 % | ya |
| B | bias | 4.17 / 12.13 | 3.99 / 12.31 | 0.26 | 100 % | ya |
| B | off+2 | 4.03 / 11.70 | 3.89 / 11.80 | 0.27 | 100 % | ya |
| B | off−2 | 4.11 / 11.81 | 4.00 / 11.98 | 0.24 | 100 % | ya |
| C | nominal | 4.42 / 12.36 | 4.21 / 12.35 | 0.26 | 100 % | ya |
| C | bias | 4.85 / 12.60 (Stanley lulus 90 %) | 4.44 / 12.67 | 0.29 | 100 % | ya |
| C | off+2 | 4.39 / 11.49 | 4.20 / 11.74 | 0.30 | 100 % | **tidak** (HE +0.25°) |
| C | off−2 | 4.72 / 13.07 | 4.37 / 12.88 | 0.22 | 100 % | ya |

Pembanding lain (lihat `report_tables.md`):
- **opt_a_s2:** CTE 3.46–3.64 cm di semua skenario, HE 11.97–12.63°, lulus 100 %. Osilasinya 0.73–1.37°, lebih besar dari CAPS
  (0.20–0.30°) tetapi tetap ≤ 2°.
- **c3_s1:** CTE terkecil (3.10–3.44), tetapi HE selalu ~1° lebih besar dari Stanley.

## c. Kesimpulan

- **CTE: kokoh.** PPO-L CAPS lebih kecil dari Stanley k = 1 di 12/12 skenario, dengan margin 0.10–0.41 cm. Margin terkecil
  ada di B (0.10–0.18 cm).
- **HE: setara, bukan lebih baik.** Selisih CAPS − Stanley −0.19 … +0.25° (11/12 dalam ±0.2°). Hanya di A off−2 dan C off−2
  CAPS lebih baik dengan selisih > 0.01° (−0.05° dan −0.19°). Di C nominal selisihnya −0.01°, dan di sisanya CAPS sedikit lebih
  buruk. Klaim "HE lebih baik dari Stanley" tidak didukung; klaim yang kokoh adalah "HE setara".
- **Kestabilan dan kelulusan: kokoh.** Osc maks CAPS 0.20–0.30° di semua hipotesis dan skenario. Lulus KAK 100 % di semua seed
  di 12/12 skenario. Stanley sendiri gagal 1 dari 10 seed noise di C+bias.
- Hasil tidak bergantung pada asumsi g_R = 3 g_L. Urutan kontroler sama di ketiga hipotesis. Yang berubah hanya angka mutlak:
  semua kontroler sedikit lebih baik di B, sedikit lebih buruk di C.
- Batasan audit: gain hanya divariasikan sebatas tiga hipotesis hasil fit (tanpa saturasi sudut roda fisik); delay tetap d = 2;
  satu log; simulator meremehkan error mobil (~15 %).

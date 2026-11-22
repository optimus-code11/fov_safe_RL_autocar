# Pemeriksaan data lintasan (Opsi B)

Data pengguna: 36 stiker (5.8 cm, celah 2.75 cm -> periode 8.55 cm), papan 1.00 x 2.96 m. CSV berisi 32 stiker
yang terlihat di foto; 4 stiker pertama tertutup mobil.

## Skala CSV
Pusat 32 blob kuning di `track_photo.png` dicocokkan dengan CSV (transformasi similaritas, pencerminan diizinkan):
residu rata-rata 0.9 mm, maks 4.3 mm. Jadi CSV = foto x skala seragam 0.00183 m/px. Distorsi perspektif ada di FOTO
(jarak stiker di foto 9.5 cm di awal, ~8.1 cm di tengah), bukan di konversi CSV.

| Pemeriksaan | Nilai di skala CSV/foto | Nyata | Faktor koreksi |
|---|---|---|---|
| Lebar foto 528 px | 0.966 m | papan 1.00 m | +3.5 % |
| Lebar papan terdeteksi (piksel terang, 43 baris) | 0.93 m (0.86-0.96 per baris) | 1.00 m | +7.5 % (tepi papan menyentuh tepi foto) |
| Tinggi foto 1600 px | 2.93 m | papan 2.96 m | +1.0 % |
| Jarak antar-stiker rata-rata (31 segmen) | 8.66 cm | 8.55 cm | -1.3 % |

**Tidak konsisten** (arah berlawanan, rentang ~5 %), jadi **koreksi skala TIDAK diterapkan**. Satu faktor skala tidak bisa
mewakili foto berperspektif (skala lokal berubah +-10 % sepanjang papan).

## Lintasan 36 stiker
`validate_car.build_track("photo36")`: 4 stiker lurus ditambahkan sebelum stiker pertama CSV, searah segmen awal,
periode 8.55 cm. Panjang pusat stiker 1 -> 36 = 3.024 m (+ panjang stiker = 3.08 m; data pengguna ~3.07 m).
Pose awal hasil validasi tetap diukur dari stiker pertama CSV (s_off = +5.8 cm), sehingga keempat stiker tambahan ada di
belakang poros depan saat start dan tidak terlihat kamera (zona buta X < 0.17 m).
Stanley replay (validasi tahap C, 10 seed): RMS CTE 4.41 +- 0.03 cm (32 stiker) vs 4.39 +- 0.04 cm (36 stiker).

## Kecepatan per RPM
Terukur: 75 RPM -> 0.11 m/s. **Nilai lain belum diukur; diasumsikan linier** (0.00147 m/s per RPM):
v 0.20 m/s ~ 136 RPM, 0.30 m/s ~ 205 RPM (ASUMSI, harus diverifikasi dengan uji kecepatan).

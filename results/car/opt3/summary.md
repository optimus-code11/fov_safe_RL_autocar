# Opt3: PPO-L di car_n3 (noise kondisi nyata R1/R2, lock hilang >= 8 frame seperti Pi) vs Stanley k = 1

Model terpilih: **car_n3_cs1_wd200 s1** (runs/car_n3_cs1_wd200_s1/val_best.pt = `ckpt_0350.pt`) -> `deploy/models/policy_car_n3_cs1_wd200_s1.npz`

## Ringkasan temuan (ditulis tangan; angka dari tabel di bawah)

1. **Tidak ada model yang lolos kelima kriteria.** Kriteria 5 (gagal ≤ Stanley + 2 poin) berarti paling banyak 1 dari 60
   episode gagal, karena Stanley gagal 0/60 (Wilson 95 %: 0–6 %). Dari 252 checkpoint (12 run × 21), **tidak satu pun** lolos
   kriteria 1–5, bahkan bila gerbang gain statis diabaikan (`ckpt_val.json`).
   - Ada 137 checkpoint yang gagal ≤ 1/60. Sebanyak 117 di antaranya juga lolos kriteria 4, tetapi hanya 4 yang lolos
     kriteria 1 (CTE ≤ Stanley), dan 74 gagal di kriteria 2 (kehalusan).
   - Artinya checkpoint yang tidak gagal mengikuti garis lebih longgar; ada tukar-menukar antara CTE dan bertahan di tikungan.
2. **Model terpilih `cs1_wd200_s1` (`ckpt_0350`) tetap diekspor, tetapi TIDAK lolos kriteria 5**: gagal 3/60 (2–14 %).
   Urutan seleksi memilihnya karena lolos 1–4 dengan CTE terkecil di antara run yang lolos 1–4 (`cs2_wd100_s3` juga
   lolos 1–4, CTE 4.18).
   - Di lintasan nyata (sim car_n3) model ini tidak pernah gagal: CTE 4.10 vs Stanley 4.18 cm, laju setir 4.5 vs 11.6 °/s.
   - Di kondisi lama, CTE setara caps_s5: 4.26 vs 4.38 cm (validasi car_opt) dan 4.05 vs 4.02 cm (lintasan nyata). Gagal di
     validasi car_opt 5 % vs 2 %.
   - **Belum direkomendasikan untuk mobil** sebelum keputusan soal insentif menyerah (butir 3).
3. **Insentif menyerah ada, terutama dari sisi reward.**
   - **Cost tanpa diskon** (yang diukur J_C dan yang dikejar λ): cost terminal 20 lebih kecil daripada cost lanjut (laju Stanley
     0.149/langkah × sisa langkah) pada **141 dari 142** kegagalan. Titik impasnya sisa 135 langkah (≈ 0.45 m), sedangkan
     kegagalan terjadi di median 63 % panjang path (sisa ≈ 1 m, 220–450 langkah).
   - **Cost dengan diskon γ_c = 0.99** (yang dipelajari critic cost): cost lanjut paling besar 14.9 < 20, jadi critic cost
     sendiri tidak mendorong gagal.
   - **Reward:** reward per langkah semua run negatif (−4.2 s/d −10.1, didominasi w_dact 100/200 dan error). Sisa episode
     bernilai −1400 s/d −3100, sedangkan penalti gagal hanya −5. Gagal lebih awal menaikkan return, juga dengan diskon:
     −4/(1−0.99) ≈ −400 ≪ −5.
   - Untung Lagrangian median dari menyerah: +1600 s/d +4200 untuk semua run. Usulan perbaikan ada di bagian "Cek insentif";
     belum diterapkan.
4. **Gagal tidak naik monoton, tetapi datang bergelombang di pertengahan–akhir training** (`gagal_lambda_per_ckpt.png`).
   - Gelombang biasanya di iterasi 250–400. Korelasi Spearman gagal vs iterasi positif di 11 dari 12 run (+0.09 s/d +0.65).
   - Tingkat gagal validasi mengikuti 1 − selesai di training (abu-abu).
   - λ naik **setelah** gelombang gagal (reaktif): korelasi gagal vs λ di checkpoint positif di 11 dari 12 run.
   - Checkpoint awal (iterasi 50–200) sering 0 % gagal, tetapi kebanyakan tidak lolos gerbang gain statis atau CTE-nya lebih
     buruk dari Stanley.
5. **Penyebab gagal: heading tertinggal di tikungan tajam, bukan geser lateral.**
   - 130 dari 142 (92 %) diam > 3 s dimulai **di tikungan** (|κ| ≥ 1/m, R ≤ 1 m), di median 63 % panjang path.
   - Saat mulai diam, |HE| sebenarnya median 18.2°; HE tikungan maksimum Stanley di set yang sama 14.4°. |CTE| hanya ~2 cm.
   - Frame lock terakhir membaca |HE| ≈ 35° (garis di tepi pandang / lompatan deteksi). Setelah itu garis keluar pandangan dan
     mobil diam.
   - Stanley tidak pernah diam > 3 s di set ini. 12 kasus di lurus hanya terjadi pada run yang paling sering gagal.
   - Lintasan nyata (tikungan lebih landai; HE tikungan maksimum Stanley ≈ 10°) tidak memicu kegagalan ini pada satu pun dari
     12 model (0 % gagal, 10 seed noise).
6. **Kendala cost kini aktif, berbeda dari run lama.**
   - J_C 121–152 di sekitar batas 140.37. Skala λ·J_C/|R| 0.016–0.54 (run lama 0.014).
   - Di 8 dari 12 run λ masih naik di akhir training. Tiga run (`cs1_wd100_s3`, `cs1_wd200_s3`, `cs2_wd100_s3`) λ = 0
     pada 41–55 % iterasi akhir.
   - Cost FOV (frame tanpa lock) tidak menghukum diam > 3 s lebih berat daripada lock putus biasa, sehingga λ tidak secara
     khusus menekan kegagalan.

Pemilihan (set validasi car_n3, 60 path, seed 99000+; bukan set uji 40 path, bukan lintasan nyata): gerbang gain statis -> (1) RMS CTE ≤ Stanley -> (2) laju setir dan sd(Δδ)/frame ≤ 1.2× Stanley -> (3) osilasi 0.2–1 Hz ≤ 2° -> (4) lock putus dan berhenti per episode ≤ Stanley -> (5) episode gagal ≤ Stanley + 2 poin -> RMS CTE terkecil. Kriteria 5 ditambahkan setelah select pertama dan diterapkan ulang pada skor validasi tersimpan (`opt3.py rescore`).

## Training dan λ (25 % iterasi terakhir)

Batas cost d_L = 140.37 (0.95 × J_C Stanley di car_n3), sebelumnya 13.9 di car_opt. `training.png` (J_C, λ, selesai) dan `lambda.png` (λ per run, abu-abu = run lama caps_s5). Tren λ = rata-rata 10 % terakhir − rata-rata iterasi 65–75 % (> 0 = masih naik). Skala = λ·J_C / |R| per episode: bobot efektif cost relatif terhadap reward di advantage gabungan.

| run | J_C | R | λ akhir | λ maks | tren λ | % iterasi λ = 0 | skala λ·J_C/\|R\| | selesai | panjang ep |
|---|---|---|---|---|---|---|---|---|---|
| car_n3_cs1_wd100_s1 | 142.2 | -12082 | 14.63 | 62.93 | +24.44 | 0 | 0.440 | 0.70 | 871 |
| car_n3_cs1_wd100_s2 | 134.8 | -10324 | 21.89 | 62.26 | -13.97 | 0 | 0.340 | 0.97 | 963 |
| car_n3_cs1_wd100_s3 | 126.3 | -12711 | 0.00 | 41.07 | -1.40 | 41 | 0.042 | 0.94 | 952 |
| car_n3_cs1_wd200_s1 | 152.0 | -10062 | 50.62 | 68.86 | +37.82 | 0 | 0.539 | 0.95 | 982 |
| car_n3_cs1_wd200_s2 | 140.0 | -10607 | 6.85 | 51.48 | +10.42 | 3 | 0.170 | 0.97 | 972 |
| car_n3_cs1_wd200_s3 | 129.6 | -12982 | 0.00 | 28.70 | +4.75 | 49 | 0.033 | 0.95 | 956 |
| car_n3_cs2_wd100_s1 | 142.4 | -25529 | 22.04 | 32.07 | +14.40 | 30 | 0.038 | 0.61 | 836 |
| car_n3_cs2_wd100_s2 | 140.9 | -9372 | 0.29 | 39.61 | -3.08 | 13 | 0.098 | 0.97 | 975 |
| car_n3_cs2_wd100_s3 | 120.9 | -21606 | 7.83 | 37.34 | -17.52 | 55 | 0.016 | 0.87 | 941 |
| car_n3_cs2_wd200_s1 | 139.2 | -11070 | 28.51 | 57.12 | +12.85 | 0 | 0.529 | 0.74 | 908 |
| car_n3_cs2_wd200_s2 | 148.8 | -10937 | 31.21 | 46.46 | +19.18 | 6 | 0.227 | 0.92 | 967 |
| car_n3_cs2_wd200_s3 | 139.5 | -15232 | 15.47 | 45.47 | +18.80 | 25 | 0.101 | 0.97 | 994 |
| (lama) car_opt2_t05s05_s5 | 13.9 | -7750 | 7.91 | 9.15 | -0.07 | 0 | 0.014 | 1.00 | 889 |

## Checkpoint yang lolos gerbang gain statis per varian (3 seed × 21 kandidat)

| varian | lolos / kandidat |
|---|---|
| caps_s 1.0, w_dact 100 | 42 / 63 (67 %) |
| caps_s 1.0, w_dact 200 | 30 / 63 (48 %) |
| caps_s 2.0, w_dact 100 | 44 / 63 (70 %) |
| caps_s 2.0, w_dact 200 | 27 / 63 (43 %) |

## Gerbang gain statis + validasi (val_best per seed)

Gerbang = jumlah checkpoint (ckpt_*, best, last) yang lolos. Kriteria: 1 CTE, 2 kehalusan, 3 osilasi, 4 lock/berhenti, 5 gagal.

| varian | seed | gerbang | ckpt | CTE [cm] | HE [°] | laju [°/s] | sd Δδ [°] | osc 0.2–1 Hz maks [°] | putus/ep | berhenti/ep | gagal k/n [Wilson 95 %] | HE tikungan geo rms / maks [°] | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Stanley k=1** | – | – | – | 4.31 | 13.19 | 11.7 | 1.13 | 1.55 | 61.8 | 1.25 | 0/60 [0–6 %] | 8.1 / 14.4 | | | | | |
| caps_s 1.0, w_dact 100 | 1 | 10/21 | ckpt_0025.pt | 3.86 | 13.74 | 7.0 | 0.64 | 1.37 | 61.8 | 1.35 | 1/60 [0–9 %] | 8.3 / 14.1 | ✓ | ✓ | ✓ | ✗ | ✓ |
| caps_s 1.0, w_dact 100 | 2 | 18/21 | ckpt_0250.pt | 4.25 | 14.85 | 3.2 | 0.27 | 1.94 | 55.4 | 1.62 | 28/60 [35–59 %] | 13.9 / 19.2 | ✓ | ✓ | ✓ | ✗ | ✗ |
| caps_s 1.0, w_dact 100 | 3 | 14/21 | ckpt_0025.pt | 4.16 | 15.25 | 4.1 | 0.37 | 2.22 | 55.7 | 1.78 | 30/60 [38–62 %] | 13.7 / 18.8 | ✓ | ✓ | ✗ | ✗ | ✗ |
| caps_s 1.0, w_dact 200 | 1 | 12/21 | ckpt_0350.pt | 4.03 | 13.36 | 4.7 | 0.38 | 1.61 | 58.9 | 1.22 | 3/60 [2–14 %] | 8.4 / 14.2 | ✓ | ✓ | ✓ | ✓ | ✗ |
| caps_s 1.0, w_dact 200 | 2 | 8/21 | ckpt_0350.pt | 3.95 | 13.73 | 4.0 | 0.33 | 1.32 | 62.1 | 1.53 | 5/60 [4–18 %] | 8.9 / 14.9 | ✓ | ✓ | ✓ | ✗ | ✗ |
| caps_s 1.0, w_dact 200 | 3 | 10/21 | ckpt_0025.pt | 3.78 | 14.47 | 4.1 | 0.39 | 0.82 | 62.3 | 1.38 | 11/60 [11–30 %] | 11.0 / 16.1 | ✓ | ✓ | ✓ | ✗ | ✗ |
| caps_s 2.0, w_dact 100 | 1 | 15/21 | ckpt_0025.pt | 3.94 | 14.10 | 5.8 | 0.59 | 1.27 | 64.3 | 1.60 | 8/60 [7–24 %] | 10.0 / 15.8 | ✓ | ✓ | ✓ | ✗ | ✗ |
| caps_s 2.0, w_dact 100 | 2 | 11/21 | ckpt_0200.pt | 3.32 | 13.98 | 5.1 | 0.41 | 1.94 | 54.9 | 1.58 | 24/60 [29–53 %] | 12.4 / 17.7 | ✓ | ✓ | ✓ | ✗ | ✗ |
| caps_s 2.0, w_dact 100 | 3 | 18/21 | last.pt | 4.18 | 13.21 | 5.1 | 0.43 | 1.99 | 57.9 | 1.22 | 3/60 [2–14 %] | 8.5 / 14.5 | ✓ | ✓ | ✓ | ✓ | ✗ |
| caps_s 2.0, w_dact 200 | 1 | 10/21 | ckpt_0300.pt | 5.79 | 11.58 | 8.0 | 0.59 | 1.93 | 50.0 | 0.88 | 1/60 [0–9 %] | 8.0 / 15.4 | ✗ | ✓ | ✓ | ✓ | ✓ |
| caps_s 2.0, w_dact 200 | 2 | 13/21 | ckpt_0025.pt | 4.02 | 15.10 | 3.6 | 0.35 | 0.66 | 63.7 | 2.00 | 17/60 [19–41 %] | 12.0 / 17.3 | ✓ | ✓ | ✓ | ✗ | ✗ |
| caps_s 2.0, w_dact 200 | 3 | 4/21 | ckpt_0025.pt | 3.97 | 14.44 | 5.3 | 0.55 | 0.93 | 63.4 | 1.68 | 11/60 [11–30 %] | 10.9 / 16.3 | ✓ | ✓ | ✓ | ✗ | ✗ |

Kriteria 5: gagal ≤ Stanley + 2 poin, yaitu ≤ 2.0 % (dengan n = 60: paling banyak 1 episode gagal). Interval Wilson 95 % menunjukkan resolusi set validasi: dengan 60 episode, 0 gagal masih cocok dengan tingkat gagal sebenarnya sampai ~6 %. Catatan kriteria 4: episode yang gagal lebih pendek, sehingga putus/berhenti per episode bias ke bawah pada run yang sering gagal.

## Tingkat gagal per checkpoint selama training

`gagal_lambda_per_ckpt.png`: tingkat gagal validasi car_n3 (60 episode, set yang sama dengan seleksi) untuk SEMUA checkpoint, termasuk yang tidak lolos gerbang (lingkaran kosong), dengan interval Wilson 95 %, λ (sumbu kanan) dan 1 − selesai di training (abu-abu). ρ = korelasi Spearman gagal vs iterasi (> 0 = gagal naik seiring training).

| run | gagal it 25 | it 100 | it 250 | it 475 | last | min (it) | ρ(gagal, iterasi) | ρ(gagal, λ di ckpt) |
|---|---|---|---|---|---|---|---|---|
| cs1_wd100_s1 | 2 | 0 | 55 | 8 | 8 | 0 (75) | +0.65 | +0.48 |
| cs1_wd100_s2 | 30 | 0 | 47 | 0 | 0 | 0 (50) | +0.16 | +0.46 |
| cs1_wd100_s3 | 50 | 0 | 42 | 0 | 0 | 0 (50) | +0.10 | +0.06 |
| cs1_wd200_s1 | 30 | 2 | 0 | 5 | 5 | 0 (50) | +0.09 | +0.23 |
| cs1_wd200_s2 | 88 | 17 | 0 | 2 | 0 | 0 (125) | -0.02 | +0.49 |
| cs1_wd200_s3 | 18 | 2 | 8 | 0 | 0 | 0 (50) | +0.17 | +0.07 |
| cs2_wd100_s1 | 13 | 0 | 0 | 18 | 13 | 0 (50) | +0.64 | +0.18 |
| cs2_wd100_s2 | 5 | 0 | 0 | 0 | 2 | 0 (75) | +0.31 | +0.51 |
| cs2_wd100_s3 | 27 | 0 | 0 | 8 | 5 | 0 (50) | +0.51 | +0.54 |
| cs2_wd200_s1 | 87 | 0 | 0 | 13 | 17 | 0 (50) | +0.57 | +0.68 |
| cs2_wd200_s2 | 28 | 3 | 0 | 8 | 5 | 0 (50) | +0.51 | +0.36 |
| cs2_wd200_s3 | 18 | 2 | 0 | 0 | 0 | 0 (50) | +0.48 | -0.23 |

## Cek insentif "menyerah" (gagal karena diam > 3 s)

Cost per langkah = 1 bila frame tanpa lock; gagal menambah cost terminal c_term = 20 (dan reward −5). Laju cost Stanley di set validasi = **0.149 /langkah** (episode terburuk 0.309), laju maju 3.37 mm/langkah (termasuk diam). Sisa langkah = sisa panjang path / laju maju Stanley. Cost lanjut = laju cost Stanley × sisa langkah. Titik impas: c_term = cost lanjut pada sisa 135 langkah (≈ 0.45 m); bila sisa path lebih panjang dari itu, gagal **lebih murah** daripada melanjutkan.

Diskon: critic cost belajar dengan γ_c = 0.99, sehingga cost lanjut yang 'dirasakan' policy paling besar laju × 1/(1−γ_c) = 14.9, sedangkan cost terminal 20 diterima utuh di langkah gagal.

Reward: laju reward per langkah run itu sendiri (bobot reward training run tersebut, tanpa penalti gagal). Bila negatif, setiap langkah tambahan menurunkan return; untung Lagrangian dari menyerah = (−penalti − R lanjut) − λ (c_term − C lanjut), λ = rata-rata 25 % iterasi terakhir. > 0 berarti gagal lebih awal menaikkan objektif PPO-L.

| kontroler | gagal diam>3 s | sisa langkah (median) | C lanjut (median) | c_term < C lanjut | C lanjut diskon (median) | reward/langkah run | R lanjut (median) | λ | untung Lagrangian menyerah (median) |
|---|---|---|---|---|---|---|---|---|---|
| Stanley k=1 | 0/60 | – | – | 0/0 | – | – | – | – | – |
| cs1_wd100_s1 | 1/60 | 270 | 40.2 | 1/1 | 13.9 | -5.26 | -1423 | 37.3 | +2172 |
| cs1_wd100_s2 | 28/60 | 443 | 65.9 | 28/28 | 14.7 | -6.87 | -3047 | 26.0 | +4237 |
| cs1_wd100_s3 | 30/60 | 446 | 66.4 | 29/30 | 14.7 | -6.97 | -3112 | 4.3 | +3305 |
| cs1_wd200_s1 | 3/60 | 289 | 42.9 | 3/3 | 14.1 | -5.37 | -1551 | 35.7 | +2364 |
| cs1_wd200_s2 | 5/60 | 277 | 41.2 | 5/5 | 13.9 | -5.49 | -1519 | 12.9 | +1788 |
| cs1_wd200_s3 | 11/60 | 327 | 48.6 | 11/11 | 14.3 | -5.01 | -1638 | 3.3 | +1728 |
| cs2_wd100_s1 | 8/60 | 312 | 46.3 | 8/8 | 14.2 | -5.42 | -1689 | 6.9 | +1865 |
| cs2_wd100_s2 | 24/60 | 376 | 55.9 | 24/24 | 14.5 | -4.20 | -1576 | 6.5 | +1804 |
| cs2_wd100_s3 | 3/60 | 264 | 39.2 | 3/3 | 13.8 | -5.84 | -1542 | 2.8 | +1590 |
| cs2_wd200_s1 | 1/60 | 219 | 32.5 | 1/1 | 13.2 | -10.14 | -2219 | 42.1 | +2742 |
| cs2_wd200_s2 | 17/60 | 345 | 51.3 | 17/17 | 14.4 | -6.09 | -2101 | 16.7 | +2619 |
| cs2_wd200_s3 | 11/60 | 326 | 48.4 | 11/11 | 14.3 | -5.61 | -1827 | 11.1 | +2136 |

Usulan (belum diterapkan, menunggu keputusan): cost terminal sebanding sisa episode, misalnya c_term = c_maks × sisa langkah dengan c_maks = 1 (batas atas cost indikator) atau = laju cost terburuk Stanley (0.309); penalti reward gagal juga sebanding sisa langkah (mis. |laju reward run| × sisa langkah), atau reward per langkah digeser agar tidak negatif. Dengan begitu gagal tidak pernah lebih murah daripada menyelesaikan lintasan, baik dari sisi cost maupun reward.

## Penyebab kegagalan: di mana mobil diam > 3 s

Frame mulai diam (lock hilang ≥ 8 frame). Zona: tikungan = |κ path| ≥ 1/m di posisi mobil; 'lurus, tikungan ≤ 0.4 m' = mobil di lurus tetapi ada |κ| ≥ 1/m dalam 0.4 m di depan (titik pandang rho). |HE| geo = heading error sebenarnya saat mulai diam; |HE| detektor = nilai terukur di frame terakhir yang masih lock.

| kontroler | n | tikungan | lurus, tikungan ≤ 0.4 m | lurus | posisi s/L (median) | \|HE\| geo saat diam [°] (median) | \|HE\| geo maks 1 s sebelum [°] | \|HE\| detektor lock terakhir [°] | \|CTE\| geo [cm] |
|---|---|---|---|---|---|---|---|---|---|
| Stanley k=1 | 0 | | | | | | | | |
| cs1_wd100_s1 | 1 | 1 | 0 | 0 | 0.75 | 18.6 | 18.8 | 39.8 | 0.2 |
| cs1_wd100_s2 | 28 | 24 | 0 | 4 | 0.56 | 18.6 | 18.6 | 31.6 | 2.6 |
| cs1_wd100_s3 | 30 | 23 | 0 | 7 | 0.56 | 17.8 | 17.9 | 30.8 | 2.7 |
| cs1_wd200_s1 | 3 | 3 | 0 | 0 | 0.73 | 18.8 | 18.8 | 41.7 | 0.3 |
| cs1_wd200_s2 | 5 | 5 | 0 | 0 | 0.75 | 18.8 | 18.8 | 37.5 | 1.6 |
| cs1_wd200_s3 | 11 | 11 | 0 | 0 | 0.67 | 17.3 | 17.4 | 35.3 | 2.4 |
| cs2_wd100_s1 | 8 | 8 | 0 | 0 | 0.70 | 18.1 | 18.1 | 35.5 | 1.6 |
| cs2_wd100_s2 | 24 | 24 | 0 | 0 | 0.60 | 17.7 | 17.7 | 36.4 | 2.2 |
| cs2_wd100_s3 | 3 | 3 | 0 | 0 | 0.76 | 19.9 | 19.9 | 40.2 | 0.6 |
| cs2_wd200_s1 | 1 | 1 | 0 | 0 | 0.81 | 21.4 | 21.4 | 42.8 | 0.4 |
| cs2_wd200_s2 | 17 | 16 | 0 | 1 | 0.62 | 18.3 | 18.3 | 33.5 | 2.4 |
| cs2_wd200_s3 | 11 | 11 | 0 | 0 | 0.67 | 17.5 | 17.5 | 38.1 | 2.1 |
| **semua RL (12 val_best)** | 142 | 130 | 0 | 12 | 0.63 | 18.2 | 18.2 | 34.9 | 2.2 |

## Gerbang gain statis val_best (CTE −2.5 / −2 / +2 cm, he 0, v_obs 0.11, 30 langkah)

| model | δ_30 [°] (−2.5 / −2 / +2 cm) | rasio maks vs Stanley-Pi | rayapan maks \|δ30−δ10\| [°] | gerbang |
|---|---|---|---|---|
| caps_s5 (lama) | -7.32 / -5.92 / 5.92 | 1.95 | 0.00 | lolos |
| opt_a_s2 (lama) | -21.28 / -19.68 / 19.68 | 6.49 | 2.03 | tidak |
| cs1_wd100 s1 | -6.73 / -5.43 / 5.43 | 1.79 | 0.00 | lolos |
| cs1_wd100 s2 | -2.48 / -2.00 / 2.00 | 0.66 | 0.00 | lolos |
| cs1_wd100 s3 | -2.41 / -1.93 / 1.93 | 0.64 | 0.00 | lolos |
| cs1_wd200 s1 | -7.07 / -5.73 / 5.73 | 1.89 | 0.08 | lolos |
| cs1_wd200 s2 | -5.57 / -4.53 / 4.53 | 1.49 | 0.10 | lolos |
| cs1_wd200 s3 | -3.44 / -2.76 / 2.76 | 0.91 | 0.00 | lolos |
| cs2_wd100 s1 | -3.42 / -2.75 / 2.75 | 0.91 | 0.00 | lolos |
| cs2_wd100 s2 | -5.53 / -4.47 / 4.47 | 1.48 | 0.09 | lolos |
| cs2_wd100 s3 | -6.74 / -5.49 / 5.49 | 1.81 | 0.06 | lolos |
| cs2_wd200 s1 | -2.97 / -2.40 / 2.40 | 0.79 | 0.14 | lolos |
| cs2_wd200 s2 | -2.74 / -2.20 / 2.20 | 0.73 | 0.00 | lolos |
| cs2_wd200 s3 | -2.97 / -2.39 / 2.39 | 0.79 | 0.00 | lolos |

Stanley-Pi: −3.84 / −3.03 / +3.03°.

## Lintasan nyata (sim car_n3, 0.11 m/s, 10 seed noise; hanya pelaporan, tidak dipakai untuk memilih)

| kontroler | CTE [cm] | HE [°] | laju [°/s] | sd Δδ [°] | osc 0.2–1 Hz maks [°] | putus/run | berhenti/run | gagal % | lulus KAK % | HE tikungan geo rms / maks [°] | HE tikungan detektor p95 [°] | δ maks [°] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Stanley k=1 | 4.18 | 12.58 | 11.6 | 1.13 | 0.80 | 55.7 | 1.90 | 0 | 100 | 6.6 / 10.0 | 28.8 | 16.5 |
| cs1_wd100_s1 | 3.92 | 13.09 | 6.5 | 0.58 | 1.12 | 52.9 | 1.00 | 0 | 100 | 6.3 / 10.4 | 29.1 | 14.1 |
| cs1_wd100_s2 | 7.58 | 17.18 | 3.9 | 0.32 | 0.71 | 57.9 | 1.10 | 0 | 0 | 15.4 / 26.6 | 40.2 | 12.0 |
| cs1_wd100_s3 | 7.22 | 17.71 | 5.3 | 0.48 | 0.80 | 66.0 | 1.50 | 0 | 0 | 15.8 / 25.5 | 42.1 | 15.2 |
| **cs1_wd200_s1 (terpilih)** | 4.10 | 12.83 | 4.5 | 0.36 | 1.14 | 55.0 | 1.80 | 0 | 100 | 6.2 / 9.9 | 30.9 | 13.3 |
| cs1_wd200_s2 | 4.01 | 12.95 | 4.2 | 0.33 | 1.49 | 54.4 | 1.10 | 0 | 100 | 6.8 / 10.8 | 31.5 | 13.0 |
| cs1_wd200_s3 | 4.40 | 14.91 | 4.5 | 0.38 | 0.83 | 51.8 | 0.70 | 0 | 100 | 10.3 / 15.2 | 37.0 | 13.0 |
| cs2_wd100_s1 | 4.56 | 14.36 | 6.2 | 0.60 | 0.93 | 55.8 | 0.90 | 0 | 90 | 8.8 / 13.4 | 33.7 | 13.5 |
| cs2_wd100_s2 | 4.01 | 16.40 | 6.3 | 0.52 | 1.22 | 59.0 | 1.30 | 0 | 100 | 12.4 / 18.1 | 38.9 | 16.2 |
| cs2_wd100_s3 | 4.23 | 12.53 | 5.5 | 0.45 | 1.22 | 55.9 | 1.60 | 0 | 100 | 6.1 / 9.7 | 28.3 | 13.5 |
| cs2_wd200_s1 | 5.53 | 10.31 | 8.1 | 0.59 | 1.01 | 35.3 | 0.50 | 0 | 0 | 6.3 / 12.2 | 24.2 | 14.8 |
| cs2_wd200_s2 | 5.28 | 16.60 | 3.9 | 0.36 | 0.53 | 65.0 | 1.50 | 0 | 0 | 12.8 / 19.4 | 41.6 | 12.7 |
| cs2_wd200_s3 | 4.64 | 14.76 | 5.8 | 0.57 | 0.57 | 56.8 | 1.20 | 0 | 90 | 10.3 / 15.4 | 35.5 | 14.2 |

Grafik CTE / HE / δ / lock satu lintasan mirip nyata: `lintasan_nyata_cte_he_delta.png`.

## Kondisi bersih (preset lama): apakah model terpilih turun dibanding caps_s5?

Validasi car_opt = 60 path seed 98000+ (set yang dipakai memilih caps_s5 / opt_a_s2; noise lama, lost ≥ 8 = gagal). Lintasan nyata noise lama = preset car_train (evaluasi RL lama), 10 seed. Hanya pelaporan.

| kontroler | set | CTE [cm] | HE [°] | laju [°/s] | sd Δδ [°] | osc 0.2–1 Hz maks [°] | putus/ep | gagal % | lulus KAK % |
|---|---|---|---|---|---|---|---|---|---|
| Stanley k=1 | validasi car_opt | 4.55 | 14.01 | 9.8 | 0.93 | 1.39 | 6.4 | 2 | 67 |
| Stanley k=1 | lintasan nyata, noise lama | 4.31 | 12.43 | 10.2 | 0.95 | 0.62 | 3.6 | 0 | 100 |
| caps_s5 (opt2, uji mobil) | validasi car_opt | 4.38 | 13.96 | 6.6 | 0.58 | 1.67 | 6.2 | 2 | 68 |
| caps_s5 (opt2, uji mobil) | lintasan nyata, noise lama | 4.02 | 12.27 | 6.5 | 0.55 | 0.83 | 4.1 | 0 | 100 |
| opt_a_s2 (uji mobil) | validasi car_opt | 3.90 | 14.16 | 15.4 | 0.74 | 11.87 | 6.5 | 2 | 80 |
| opt_a_s2 (uji mobil) | lintasan nyata, noise lama | 3.49 | 12.17 | 14.7 | 0.68 | 2.89 | 4.6 | 0 | 100 |
| cs1_wd200_s1 (terpilih, car_n3) | validasi car_opt | 4.26 | 14.32 | 4.2 | 0.34 | 1.91 | 6.5 | 5 | 65 |
| cs1_wd200_s1 (terpilih, car_n3) | lintasan nyata, noise lama | 4.05 | 12.65 | 3.9 | 0.30 | 1.23 | 4.0 | 0 | 100 |

## Ekspor

- `deploy/models/policy_car_n3_cs1_wd200_s1.npz` dari `runs/car_n3_cs1_wd200_s1/val_best.pt`
- gerbang gain statis pada .npz: lolos (rasio 1.89, rayapan 0.08°)
- `tests/test_deploy.py`: 1500 langkah (27 tanpa lock): max |obs deploy - obs sim| = 1.19e-07, max |delta deploy - delta sim| = 4.47e-08 rad / filter orde-1: beta = 0.0 / [OK] deploy/rl_steer.py identik dengan simulator (< 1e-6)

## Catatan metode

**Preset car_n3** = car_n2 (noise kondisi nyata R1/R2: lock putus-sambung + lompatan garis di tikungan, DR noise ×0.5–1.5) +
`lost_mode="resume"`. Lock hilang ≥ 8 frame membuat mobil diam (v = 0, setir ditahan; `go = lost < 8` di `stanley_field.py`).
Mobil jalan lagi saat lock kembali dengan ramp kecepatan diulang, dan reward progres 0 selama diam. Episode gagal bila diam
> 3 s, dengan `fail_penalty` + `c_term` yang sama seperti kegagalan lama. Frame diam tetap dihitung sebagai frame tanpa lock
di cost FOV. Preset lama identik (`car` dan `car_n2` diuji sama sebelum/sesudah).

Validasi Stanley k = 1 di car_n3 (`results/car/noise_dec/costs_car_n3.json`, `sim_n3.json`):

| | gagal | berhenti per run | J_C | d_L = 0.95 × J_C |
|---|---|---|---|---|
| distribusi training (300 episode) | 2 % | 1.25 (0: 50 %, 1: 21 %, 2: 12 %, ≥3: 18 %) | 147.75 ± 94.0 | **140.37** |
| lintasan nyata (100 seed noise) | 0 % | 0.81 (0: 50 %) | – | – |
| mobil R2 (4 run, cahaya redup) | – | 1 / 0 / 8 / 1 | – | – |

Stanley gagal 2 % (< 25 %), jadi training dilanjutkan.

**`--caps-sigma` per komponen** (fitur baru; 1 nilai = perilaku lama, dan training singkat terbukti identik).
Nilainya diambil dari sd per frame log Stanley R2 (jendela 0.5–9 s, pasangan frame lock), dalam satuan observasi v3:
he/(π/4) = 0.0661 (2.97°), α/30° = 0.0500 (1.50°), cte/0.10 = 0.1215 (1.21 cm). δ_sent, a_prev, v = 0, karena ketiganya
state internal tanpa noise ukur. Ini sd dari BEDA per frame, yaitu skala perubahan observasi antar frame yang memang
harus diredam oleh CAPS spasial.

**Patch deploy `rl.reset()` sebelum armed** (`deploy/stanley_field_rl.patch`, `pi_patch_rl_roi_delay.patch`, dan patch tambahan
`stanley_field_rl_reset.patch` untuk Pi yang sudah dipatch). Semua `patch --dry-run` bersih pada `pi_code` dan
`stanley_field_v5`, dan `tools/pi_dryrun.py` pada video run identifikasi berjalan tanpa error.
**Temuan:** `rl.reset()` saja tidak menghilangkan rayapan selama hitungan mundur, karena `last_delta_sent` (keluaran RateLimiter,
yang saat belum armed tidak dikirim ke servo) tetap diumpan balik. Simulasi 3 s diam pada CTE −2.5 cm:

| policy | tanpa reset | `rl.reset()` tiap frame | `rl.reset()` + `last_delta_sent = 0` |
|---|---|---|---|
| caps_s5 | −7.32° | −6.78° | −4.82° (= frame pertama) |
| opt_a_s2 | −21.28° | −6.14° | −3.29° (= frame pertama) |

**Diterapkan (disetujui):** blok `if rl is not None and not armed:` sekarang berisi `rl.reset()`, `last_delta_sent = 0.0`,
dan `steer_rl.reset(0.0)` (method `RateLimiter.reset` ada di `controllers.py` v5, dan file itu tidak diubah).
- Uji gain statis versi deploy (`tools/static_gain.py --unarmed --steps 90`): opt_a_s2 tetap −3.29° (−2.5 cm) dan caps_s5
  tetap −4.82° selama 90 frame, dengan rentang 0.000°.
- Dry-run kode Pi pada video run identifikasi, opt_a_s2, `--auto-start 3` (90 frame belum armed): `delta_cmd` versi lama
  0.34 → 7.71°, versi baru tetap 0.34°.
- Jalur Stanley identik: dry-run Stanley deterministik memberi `log.csv` yang sama byte demi byte antara kode Pi ASLI,
  deploy commit sebelumnya, dan deploy baru. Patch tambahan `stanley_field_rl_reset.patch` hanya menambah baris
  (0 baris dihapus).
- `patch --dry-run` bersih: patch penuh dan patch ROI pada `pi_code` / `stanley_field_v5` bersih, dan patch tambahan pada
  Pi dengan patch RL lama (hasilnya identik dengan v5 bersih + patch penuh baru).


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

# Diagnostik: semua checkpoint car_he di lintasan nyata (BUKAN pemilihan, tidak diekspor)

`python final_he.py diag`. 378 checkpoint (18 run × 21), lintasan nyata 0.11 m/s, 5 seed noise. Data mentah ada di
`diag_all_ckpts_real.json`. Lintasan nyata di sini hanya dipakai untuk menjelaskan hasil. Tidak ada checkpoint yang dipilih atau
diekspor dari data ini.

## Temuan

1. **Training car_he menghasilkan checkpoint yang mendominasi Stanley k = 1.0** (CTE < 4.28, HE < 12.31, lock ≥ 98.42,
   lulus 100 %): **26 dari 378**. Contoh: a2_s1 ckpt_0450 (CTE 3.93 / HE 11.74 / osc 0.26), a3_s1 best.pt (4.01 / 11.82 / 0.25),
   a2_s1 last.pt (3.85 / 11.87 / 0.20).
2. **Hambatannya adalah aturan pemilihan, bukan training.** Aturan yang dipakai (`final_he.select`): % lulus KAK validasi tertinggi,
   lalu HE_val < HE_val(k=1), lalu CTE_val. Path validasi car_he lebih tajam dari lintasan nyata (Stanley k = 1 hanya lulus
   47.5 % di validasi; gagal karena CTE > 5 cm). Checkpoint yang menukar CTE dengan HE lebih sering gagal KAK di validasi
   (28–57 %), sehingga kalah di kunci pertama walaupun HE_val-nya di bawah Stanley.
3. **Koreksi pesan commit e16b1e7:** kalimat "tidak ada checkpoint yang HE_val-nya < 17.78 (terendah 18.0)" hanya berlaku
   untuk checkpoint yang **terpilih**. Secara keseluruhan, 30 dari 378 checkpoint punya HE_val < 17.78.
4. Kriteria HE validasi cukup prediktif untuk dominasi di lintasan nyata:

| Kelompok (dipilah dari validasi saja) | n | mendominasi k = 1 di nyata |
|---|---|---|
| HE_val ≥ HE_val(k=1) = 17.78° | 348 | 9 (3 %) |
| HE_val < 17.78° | 30 | 17 (57 %) |
| HE_val < 17.78° dan lulus_val ≥ lulus_val(k=1) = 47.5 % | 11 | 9 (82 %) |

Korelasi validasi vs nyata antar checkpoint: HE 0.56, CTE 0.66.

## Catatan metodologi

Aturan alternatif ("lulus_val ≥ Stanley k=1, lalu HE_val < Stanley k=1, lalu CTE") hanya memakai data validasi. Tetapi aturan
ini dirumuskan **setelah** melihat hasil di lintasan nyata. Bila dipakai, hasilnya harus dilaporkan sebagai pemilihan yang
diinformasikan oleh diagnostik ini, bukan sebagai uji yang benar-benar buta.

# Tugas akhir: PPO-L vs Stanley KAK, ringkasan + protokol uji mobil

Setup uji (simulasi): lintasan nyata 36 stiker, tanpa ROI, v_real 0.11 m/s, noise detektor hasil kalibrasi, 10 seed noise.
Lintasan nyata **tidak** dipakai untuk training maupun pemilihan checkpoint. Tabel lengkap ada di `final_table.md`.

## 1. Hasil (apa adanya)

| | RMS CTE [cm] | CTE maks [cm] | RMS HE [°] | max \|α\| [°] | lock [%] | osc > 1 Hz [°] (maks) | δ maks [°] | lulus KAK |
|---|---|---|---|---|---|---|---|---|
| Stanley k = 0.8 | 4.72 ± 0.08 | 14.6 | **11.54** | **12.7** | 98.51 | 0.27 (0.35) | 13.9 | 100 % |
| Stanley k = 1.0 | 4.28 ± 0.06 | 11.8 | 12.31 | 14.7 | 98.42 | 0.17 (0.22) | 12.8 | 100 % |
| Stanley k = 1.2 | 3.90 ± 0.06 | 12.7 | 12.96 | 16.4 | 98.34 | 0.13 (0.16) | 13.2 | 100 % |
| **PPO-L car_final_c3** (3 seed) | **2.92 ± 0.23** | **11.6** | 14.08 ± 0.49 | 21.4 | **98.53** | 0.78 (1.23) | 21.3 | **100 %** |
| (pembahasan) Stanley k = 4.0 | 2.07 | 9.8 | 15.97 | 31.5 | 98.62 | 1.82 | 24.6 | 100 % |

c3 = w_dact 100, w_alpha 1, w_psi 1, w_e 2, e_ref 0.03. Varian ini dipilih karena skor validasinya (path acak) terbaik:
lulus 99 %, 94 % episode osc < 1°. Varian lain di `final_table.md`.

| Target | Tercapai? |
|---|---|
| RMS CTE lebih baik dari ketiga Stanley KAK | **ya**: 2.92 vs 3.90 / 4.28 / 4.72 cm (25–38 % lebih kecil) |
| RMS HE lebih baik dari ketiga Stanley KAK | **tidak**: 14.08 vs 11.54 / 12.31 / 12.96° (tidak ada varian yang mencapai, terbaik c6 12.96) |
| lock minimal setara | **ya**: 98.53 vs 98.34–98.51 % |
| FOV (max \|α\|) minimal setara | **tidak**: 21.4 vs 12.7–16.4° |
| osilasi < 1.0° | **tidak sepenuhnya**: rata-rata 0.78°, tetapi seed s2 maks 1.23° (s1 maks 0.76°, s3 0.95°) |
| lulus KAK 100 % semua seed | **ya** (semua 6 varian, semua seed) |

## 2. Mengapa HE tidak tercapai: diagnostik Pareto (`pareto_cte_he.png`, `pareto_diagnostic.json`)

Semua 366 checkpoint dari 18 run (+ policy lama) dan Stanley k 0.3–4 dievaluasi di lintasan nyata. Ini hanya diagnostik,
tidak dipakai untuk memilih policy.

- **HE detektor praktis sama dengan α** (korelasi 0.96–0.98), dan bukan ψ geometris (0.3–0.5). HE diukur dari arah stiker di depan
  (X ≈ 0.2–0.4 m), sehingga di tikungan R ≈ 0.5–0.6 m HE besar ketika mobil menempel garis. **Bagi Stanley, CTE dan HE berlawanan**:
  k naik menurunkan CTE tetapi menaikkan HE (k 0.8: 4.72 / 11.5°, k 1.2: 3.90 / 13.0°).
- **PPO-L mendominasi kurva Stanley.** Pada CTE yang sama, HE PPO-L ~1° lebih kecil (mis. CTE 3.9: Stanley 13.0°, PPO-L 11.8–11.9°),
  atau pada HE yang sama CTE-nya ~0.5–0.8 cm lebih kecil.
- **Target = CTE lebih baik dari k 1.2 DAN HE lebih baik dari k 0.8**, dua ujung kurva Stanley yang berbeda. **Tidak ada satu pun dari 366
  checkpoint di daerah itu.** Yang terdekat (lulus, osc < 1°) adalah c2_s3 ckpt_0350 (CTE 3.81 / HE 11.92) dan c6_s3 last (4.08 / 11.48),
  yang meleset ~0.4° atau ~0.2 cm.
- Pemilihan checkpoint (lulus, lalu osc, lalu CTE + HE) memilih checkpoint ber-CTE kecil, dan di lintasan nyata HE-nya lebih tinggi
  daripada di validasi (validasi c3 12.1°, nyata 14.1°). Lintasan nyata (R_min 0.50 m) ada di ujung tajam distribusi training (R_min 0.5–1.5 m).
- Training: rata-rata 3 seed memenuhi batas cost di semua varian (J_C 14.5–14.8 ≤ 16.2; J_E 0.8–22 ≤ 24.7), tetapi per iterasi hanya
  6–37 % feasible, dan λ belum turun ke 0 (c3 λ ≈ 72, `training_car_final_*.json`).

## 3. Policy untuk mobil

`deploy/models/policy_car_final_c3_s1.npz` (dari `runs/car_final_c3_s1/val_best.pt`, seed dengan skor validasi terbaik di c3:
100 % episode osc < 1°). Seed ini di lintasan nyata (sim): RMS CTE 3.21 cm, RMS HE 13.39°, osc maks 0.76°, lulus 100 %.
Prediksi Stanley k = 1: CTE 4.28 cm, HE 12.31°.

- `python tests/test_deploy.py --ckpt runs/car_final_c3_s1/val_best.pt`: max |δ deploy − δ sim| = 6.8e-8 rad (1551 langkah, 28 tanpa lock).
- Dry-run kode Pi + `pi_patch_rl_roi_delay.patch` (atau `stanley_field_rl.patch`) pada video run identifikasi: jalan sampai selesai tanpa error.
- Simulator meremehkan CTE (~15 %, validasi Stanley 4.43 sim vs 5.10 mobil). Trim servo harus dikalibrasi karena policy simetris.

## 4. Perintah uji mobil (tanpa ROI, 0.11 m/s = 75 RPM, tanpa ubah config.yaml)

Laptop (folder `fov_safe_rl`):

```bash
python tests/test_deploy.py --ckpt runs/car_final_c3_s1/val_best.pt
scp deploy/rl_steer.py deploy/lane_obs.py deploy/stanley_field_rl.patch pi@<ip>:~/stanley_field/
scp deploy/models/policy_car_final_c3_s1.npz pi@<ip>:~/stanley_field/models/
```

Pi (`~/stanley_field`). Patch sekali; lewati bila patch Opsi B sudah terpasang, karena isinya sama plus ROI yang default mati:

```bash
cp stanley_field.py stanley_field.py.bak
patch -p1 --dry-run < stanley_field_rl.patch && patch -p1 < stanley_field_rl.patch
python3 stanley_field.py --dry-run --controller rl --rl-model models/policy_car_final_c3_s1.npz --rl-v 0.11   # cek arah setir, motor mati
```

Run bergantian, 3 kali masing-masing, start dari pose yang sama (titik awal lintasan, mobil lurus searah garis):

```bash
python3 stanley_field.py --controller stanley --k 1.0 --headless --auto-start 5 --max-time 40 --tag F_S1
python3 stanley_field.py --controller rl --rl-model models/policy_car_final_c3_s1.npz --rl-v 0.11 --headless --auto-start 5 --max-time 40 --tag F_P1
python3 stanley_field.py --controller stanley --k 1.0 --headless --auto-start 5 --max-time 40 --tag F_S2
python3 stanley_field.py --controller rl --rl-model models/policy_car_final_c3_s1.npz --rl-v 0.11 --headless --auto-start 5 --max-time 40 --tag F_P2
python3 stanley_field.py --controller stanley --k 1.0 --headless --auto-start 5 --max-time 40 --tag F_S3
python3 stanley_field.py --controller rl --rl-model models/policy_car_final_c3_s1.npz --rl-v 0.11 --headless --auto-start 5 --max-time 40 --tag F_P3
python3 analyze_run.py runs/*_F_S* runs/*_F_P* && cp runs/summary.csv runs/summary_final.csv
```

Laporkan per run: RMS CTE, CTE maks, RMS HE, lock %, osilasi > 1 Hz, δ maks, KAK lulus, selesai. Laporkan juga mean ± std per
pengendali. Run yang dihentikan operator (SPACE) dihitung gagal. Prediksi sim yang akan diuji: CTE PPO-L lebih kecil (~1 cm), HE
PPO-L lebih besar (~1°), keduanya lulus KAK.

## 5. Pengecekan tambahan: pemilihan ulang checkpoint berbobot HE (tanpa training ulang; `reselect_he.md`)

Skor validasi (path acak, BUKAN lintasan nyata) = RMS_CTE/3 cm + w · RMS_HE/10°, w ∈ {1, 2, 3}, syarat lulus KAK.
Dievaluasi di lintasan nyata (0.11 m/s, 10 seed noise, mean ± std 3 seed). Varian terbaik menurut validasi untuk ketiga w adalah c3:

| w | RMS CTE [cm] | RMS HE [°] | lock [%] | osc maks [°] | lulus | mendominasi Stanley k = 1.0 (4.28 cm / 12.31° / 98.42 %) |
|---|---|---|---|---|---|---|
| 1 | 2.78 ± 0.21 | 14.65 ± 0.16 | 98.52 | 1.57 | 100 % | **tidak** (HE) |
| 2 | 2.79 ± 0.21 | 14.53 ± 0.07 | 98.50 | 1.57 | 100 % | **tidak** (HE) |
| 3 | 2.91 ± 0.12 | 13.96 ± 0.39 | 98.49 | 1.47 | 100 % | **tidak** (HE) |

**Tidak ada varian (dari 6) dan tidak ada w yang mendominasi Stanley k = 1.0**: CTE, lock, dan lulus KAK terpenuhi, tetapi
RMS HE di lintasan nyata 12.95–14.65° (terbaik c6, 12.95°) > 12.31°. Karena itu tidak ada policy baru yang diekspor.
Sebabnya: di validasi HE antar checkpoint hanya bervariasi ~11.6–12.3° (CTE 2.2–3.0 cm), sehingga skor tetap didorong CTE.
HE validasi juga tidak terbawa ke lintasan nyata (validasi ~11.6–12.3° → nyata 13–14.7°; lintasan nyata lebih tajam).
Titik pilihan ulang ditandai di `pareto_cte_he.png`. Semuanya berada di kiri-atas, dengan CTE kecil dan HE besar.

## 6. Training ulang car_he + konfirmasi di set uji baru (`results/car/final_he/`)

- Preset `car_he` (tikungan tajam diperbanyak, R_min nyata 60 % di 0.5–0.8 m). 6 kombinasi (w_psi, w_alpha, w_e) × 3 seed,
  basis c3. Dengan aturan pemilihan semula, **tidak ada varian yang mendominasi Stanley k = 1.0** di lintasan nyata. Terdekat
  a2: CTE 3.16 / HE 12.92° vs 4.28 / 12.31° (`final_he_table.md`).
- Diagnostik (`diag.md`, bukan pemilihan): 26 dari 378 checkpoint mendominasi k = 1 di lintasan nyata. Hambatannya adalah aturan
  pemilihan: "% lulus validasi tertinggi" didahulukan, dan path validasi lebih tajam dari lintasan nyata.
- Aturan alternatif (dirumuskan **setelah** diagnostik, hanya data validasi): lulus_val ≥ Stanley k = 1, osc maks validasi ≤ 2°,
  lalu HE_val < Stanley k = 1, lalu CTE_val. Varian terpilih a2. Hanya 2 dari 3 seed memenuhi semua syarat; s3 = fallback
  (`alt_select.json`).
- **Konfirmasi di set uji baru** (40 path acak, seed yang belum pernah dipakai, R_min nyata 0.57–0.90 m, 0.11 m/s, noise;
  `testset.md`): **dominasi TIDAK terkonfirmasi**, sehingga tidak ada ekspor.

| | RMS CTE [cm] | RMS HE [°] | lulus | lock [%] | osc maks [°] |
|---|---|---|---|---|---|
| Stanley k = 1.0 | 5.34 | 17.41 | 42.5 % | 98.713 | 0.20 |
| PPO-L a2 mean 3 seed | 4.68 ± 0.69 | 17.51 ± 0.84 ✗ | 61 % | 98.68 ✗ | 3.99 |
| a2_s1 | 5.18 ✓ | 17.03 ✓ | 42.5 % ✓ (=) | 98.703 ✗ (−0.01) | 0.31 |
| a2_s2 | 5.14 ✓ | 16.80 ✓ | 42.5 % ✓ (=) | 98.705 ✗ (−0.01) | 0.89 |
| a2_s3 (fallback) | 3.70 ✓ | 18.69 ✗ | 97.5 % ✓ | 98.630 ✗ | 3.99 |
| PPO-L c3 mean 3 seed | 3.59 | 18.81 | 96 % | 98.67 | 1.32 |

  Seed s1 dan s2 lebih baik dari Stanley k = 1 di CTE dan HE, dan sama di lulus. Lock-nya 0.01 poin persen lebih rendah
  (variasi antar path ±0.20), jadi praktis seri, tetapi gagal kriteria ketat "lock ≥". Selisih CTE dan HE juga kecil
  (0.16–0.20 cm, 0.4–0.6°). Di path setajam ini, Stanley k = 1 dan kedua seed itu sama-sama hanya lulus KAK 42.5 %. Rata-rata
  3 seed tidak mendominasi karena s3 (fallback, tidak memenuhi aturan) ber-HE besar. Policy uji mobil tetap c3_s1 (bagian 3–4).

## 7. Visualisasi (`results/car/final/figs/`, `python final_figs.py figs | anim_real | anim_test`)

| File | Isi |
|---|---|
| `fig1_cte_vs_s.png` | CTE detektor (KAK) dan error lateral geometris terhadap posisi s, mean ± std 10 seed noise (Stanley k = 1, c3_s1) + c3 mean 3 seed, pita ±5 cm, tikungan T1/T2 diarsir |
| `fig2_zoom_tikungan_x10.png` | Dua tikungan: (a) skala asli; (b) lintasan diluruskan, deviasi ×10 dengan skala. Versi melengkung ×10 tidak dipakai karena deviasi Stanley di sisi dalam T2 (~5.7 cm) ×10 = 57 cm melebihi radius tikungan (~0.5 m), sehingga gambarnya terlipat |
| `fig3_batang_metrik.png` | % waktu \|CTE\| > 3 / > 5 cm, CTE maks, RMS CTE, RMS HE, lock, osilasi |
| `fig4_cdf_cte.png` | CDF \|CTE detektor\| |
| `fig5_set_uji_baru.png` | Set uji baru 40 path: % lulus KAK dan RMS CTE, Stanley k 0.8/1.0/1.2 vs c3 (mean ± std 3 seed) dan c3_s1 |
| `anim_real_aligned_s.mp4` | Animasi lintasan nyata yang disejajarkan posisi s (kedua mobil di titik lintasan yang sama), zoom skala asli, CTE vs s, waktu tiba tiap mobil |
| `anim_testpath_1_aligned_s.mp4` | Contoh ilustratif set uji: path #1 = median selisih RMS CTE (+1.51 cm) di antara 18 path tempat Stanley k = 1 gagal KAK dan c3_s1 lulus; tidak ada path sebaliknya (`anim_test_pick.json`) |
| `anim_real_aligned_s_fov.mp4` | Seperti `anim_real_aligned_s.mp4`, ditambah FOV/kamera per mobil: area pandang sebenarnya (visible(X, Y) dari bev.yaml + K, D, crop BEV 0–0.9 m × ±0.4 m), zona buta (X < 0.17 m pada Y = 0, dari kalibrasi), stiker abu-abu/terlihat/dipakai (p1, p2 tebal), garis fit detektor, titik look-ahead pada X = ρ = 0.40 m, sinar α, area berkedip merah + "LOCK HILANG". Panel pandangan kamera per kontroler (frame kendaraan). Grafik α (batas +30.1°/−32.6°), margin FOV, lock vs s |
| `anim_testpath_1_aligned_s_fov.mp4` | Versi FOV untuk path set uji #1 (Stanley k = 1 gagal KAK atau kehilangan garis, c3_s1 lulus; median selisih CTE di antara 18 path; `anim_test_fov_pick.json`). Di 40 path, semua 23 kegagalan Stanley karena KAK, tidak ada yang karena garis hilang |

File .mp4 tidak masuk git (`.gitignore`). Buat ulang dengan `python final_figs.py anim_real` / `anim_test` dan
`python final_fov.py real` / `test`. Data detektor per frame direkam dengan membungkus `LaneFinish.__call__` di proses
animasi saja. Episodenya identik dengan evaluasi (RMS CTE seed 0: 4.30 / 3.14 cm), dan lock per frame dicek sama dengan log.

Catatan α: panel α memakai α **detektor** (asin(lookahead_lat/ρ), observasi PPO-L). Nilai ini bisa melonjak sesaat karena noise
arah stiker. Contohnya, di path set uji #1 |α detektor| maks PPO-L 40.6° (satu frame, s ≈ 1.73 m) melewati batas setengah sudut
pandang 30.1°, padahal margin FOV stiker yang dipakai tetap ≥ 7.5 cm dan lock tidak hilang: ekstrapolasi garis ke X = ρ yang
meleset, bukan garis keluar pandangan. Max |α| di tabel utama adalah α **geometris** (Stanley 14.7°, c3 21.4°).

## 8. "Stanley sampai lebih dulu": memotong tikungan, jalur lebih pendek (`figs/jalur.json`)

Lintasan nyata (sim), 0.11 m/s, 10 seed noise yang sama untuk kedua kontroler. L = panjang jalur titik poros depan dari start
sampai selesai. "Ke dalam" = rata-rata error lateral ke sisi DALAM tikungan (|κ| > 1/m); + berarti memotong tikungan.

| | panjang jalur L [m] | waktu tempuh [s] | v rata-rata [m/s] | ke dalam tikungan [cm] |
|---|---|---|---|---|
| Stanley k = 1.0 | **2.418 ± 0.008** | 24.65 ± 0.87 | 0.0981 | **+3.50** |
| PPO-L c3_s1 | 2.439 ± 0.006 | 24.75 ± 0.56 | 0.0984 | +1.63 |
| PPO-L c3_s2 | 2.458 ± 0.005 | 24.84 ± 0.72 | 0.0989 | +0.30 |
| PPO-L c3_s3 | 2.450 ± 0.006 | 25.30 ± 0.45 | 0.0968 | +0.61 |

- Stanley k = 1 **memotong tikungan**. Rata-rata ia 3.5 cm ke sisi dalam (PPO-L 0.3–1.6 cm), terutama di T2, dengan deviasi sisi
  dalam sampai ~5.7 cm (`fig1`, `fig2`). Karena itu jalurnya lebih pendek: **2.02 ± 0.96 cm lebih pendek dari c3_s1** (berpasangan per
  seed noise; lebih pendek di 10/10 seed), dan 3–4 cm lebih pendek dari c3_s2/s3.
- Pada ~0.098 m/s, 2 cm ≈ **0.21 s** lebih cepat sampai. Yang teramati: Stanley sampai rata-rata **0.10 ± 1.01 s** lebih dulu
  dari c3_s1, dan lebih dulu di 7 dari 10 seed. Efeknya ada tetapi kecil. Dalam satu run, variasi waktu karena fluktuasi
  kecepatan (proses OU, std ~0.5–0.9 s) lebih besar dari selisih jalur. Jadi Stanley tidak selalu sampai lebih dulu.
- Artinya, Stanley sampai lebih dulu (bila terjadi) karena **jalurnya lebih pendek, bukan karena lebih cepat**. Kecepatan fisik kedua
  kontroler sama (rata-rata 0.098 m/s). Jalur yang lebih pendek itu didapat dengan mengorbankan tracking: CTE di T2 melewati pita
  KAK ±5 cm.

## 9. Protokol uji mobil 3 kontroler: Stanley k = 1.0, PPO-L CAPS (opt2 s5), PPO-L opt_a_s2 (`results/car/opt/`, `results/car/opt2/`)

**Diperbarui:** c3_s1 dilepas dari protokol dan diganti PPO-L CAPS. `deploy/models/policy_car_final_c3_s1.npz` tetap disimpan
(tidak diubah).

Policy:
- `deploy/models/policy_car_opt2_caps_s5.npz`, dari `runs/car_opt2_t05s05_s5/val_best.pt`. Reward detektor bersih + CAPS
  λ_T 0.5 / λ_S 0.5, tanpa filter (β = 0).
- `deploy/models/policy_car_opt_a_s2.npz`, dari `runs/car_opt_a_s2/val_best.pt`.

**Cara seed CAPS dipilih.** Dari 5 seed varian t05s05, seed dengan skor validasi tertinggi menurut aturan yang SAMA
(`final_opt.sel_key`: syarat lulus ≥ Stanley & osc maks ≤ 2°, lalu % path CTE<Stanley DAN HE<Stanley, lalu RMS CTE) dipilih
tanpa melihat lintasan nyata. Hasilnya s5: % path 48.3 % (s1 45.0, s3 45.0, s2 40.0, s4 20.0), CTE validasi 4.38 cm. Kelima seed
CAPS stabil di lintasan nyata (sim): osc maks 0.20–0.25°, lulus 100 %. Rata-rata 5 seed: CTE 4.07 vs 4.28, HE 12.32 vs 12.31
(setara). Audit gain servo (`results/car/audit_servo.md`): CTE CAPS < Stanley di 12/12 skenario hipotesis gain/bias/offset,
HE setara, osc ≤ 0.30°.

**Cara a_s2 dipilih.** Checkpoint `val_best.pt` tiap seed dipilih oleh aturan validasi yang ditetapkan **sebelum** melihat
lintasan nyata (`final_opt.py select`). Aturannya: set validasi car_opt (60 path, seed 98000+, berpasangan dengan Stanley k = 1),
syarat lulus ≥ Stanley dan osc maks ≤ 2°, lalu % path CTE<Stanley DAN HE<Stanley, lalu RMS CTE. a_s2 adalah satu-satunya
seed varian a yang checkpoint-nya lulus syarat itu. **Dua seed lain varian a (s1, s3) berosilasi** di lintasan nyata (sim): osc maks
5.1–5.4°, lulus KAK 90 %. Jadi varian a sebagai metode belum stabil. a_s2 adalah policy terbaik dari satu seed, bukan hasil yang
terbukti berulang. Di set uji 40 path, HE a_s2 kalah tipis dari Stanley k = 1 (17.47° vs 17.41°).

Prediksi sim (lintasan nyata, 0.11 m/s, 10 seed noise):

| | RMS CTE [cm] | CTE maks [cm] | RMS HE [°] | lock [%] | osc mean (maks) [°] | δ maks [°] | lulus |
|---|---|---|---|---|---|---|---|
| Stanley k = 1.0 | 4.28 | 11.8 | 12.31 | 98.42 | 0.17 (0.22) | 12.8 | 100 % |
| PPO-L CAPS s5 | 4.02 | 12.9 | 12.27 | 98.51 | 0.17 (0.22) | 14.7 | 100 % |
| PPO-L opt_a_s2 | 3.49 | 12.6 | 12.17 | 98.44 | 0.74 (0.88) | 15.9 | 100 % |
| *(c3_s1, tidak diuji lagi)* | *3.21* | *11.8* | *13.39* | *98.58* | *0.62 (0.76)* | *20.1* | *100 %* |

Cek:
- `python tests/test_deploy.py --ckpt runs/car_opt2_t05s05_s5/val_best.pt` → max |δ deploy − δ sim| = 2.7e-8 rad (1471 langkah,
  30 tanpa lock).
- `python tests/test_deploy.py --ckpt runs/car_opt_a_s2/val_best.pt` → 3.5e-8 rad.
- Dry-run kode Pi versi `deploy/` pada video mentah run identifikasi (`python tools/pi_dryrun.py --work <folder> -- <argumen>`, 1051 frame,
  jam palsu 1/30 s) berjalan sampai selesai tanpa error untuk ketiga kontroler.
- `deploy/rl_steer.py` sekarang mendukung filter orde-1 (β dibaca dari .npz). Untuk kedua policy ini β = 0, jadi perilakunya sama
  dengan versi lama. Tetap salin versi terbaru ke Pi.

Laptop:

```bash
python tests/test_deploy.py --ckpt runs/car_opt2_t05s05_s5/val_best.pt
python tests/test_deploy.py --ckpt runs/car_opt_a_s2/val_best.pt
scp deploy/rl_steer.py deploy/lane_obs.py deploy/stanley_field_rl.patch pi@<ip>:~/stanley_field/
scp deploy/models/policy_car_opt2_caps_s5.npz deploy/models/policy_car_opt_a_s2.npz pi@<ip>:~/stanley_field/models/
```

Pi (patch sekali seperti bagian 4; cek arah setir kedua policy dulu dengan motor mati):

```bash
python3 stanley_field.py --dry-run --controller rl --rl-model models/policy_car_opt2_caps_s5.npz --rl-v 0.11
python3 stanley_field.py --dry-run --controller rl --rl-model models/policy_car_opt_a_s2.npz --rl-v 0.11
```

Run bergantian S → P → A (Stanley, PPO-L CAPS, PPO-L opt_a), 3 putaran (9 run), start dari pose yang sama (titik awal lintasan,
mobil lurus searah garis), baterai dicek tiap putaran:

```bash
for i in 1 2 3; do
  python3 stanley_field.py --controller stanley --k 1.0 --headless --auto-start 5 --max-time 40 --tag O_S$i
  python3 stanley_field.py --controller rl --rl-model models/policy_car_opt2_caps_s5.npz --rl-v 0.11 --headless --auto-start 5 --max-time 40 --tag O_P$i
  python3 stanley_field.py --controller rl --rl-model models/policy_car_opt_a_s2.npz --rl-v 0.11 --headless --auto-start 5 --max-time 40 --tag O_A$i
done
python3 analyze_run.py runs/*_O_S* runs/*_O_P* runs/*_O_A* && cp runs/summary.csv runs/summary_opt.csv
```

Laporkan per run dan mean ± std per kontroler: RMS CTE, CTE maks, RMS HE, lock %, osilasi > 1 Hz, δ maks, KAK lulus, selesai.
Run yang dihentikan operator (SPACE) dihitung gagal. Hipotesis dari sim:
- **CAPS s5:** CTE ~0.25 cm lebih kecil dari Stanley, HE setara, setir sehalus Stanley (osc ~0.2°). Selisih CTE sekecil ini
  kemungkinan tidak terbedakan dengan 3 run.
- **opt_a_s2:** CTE ~0.8 cm lebih kecil, HE setara (selisih sim 0.14°, di bawah variasi antar run), setir lebih aktif
  (osc > 1 Hz ~0.7–0.9°).
  - **Sim memperlihatkan ayunan setir lambat di bagian lurus:** ±10°, ~0.35 Hz, RMS δ lurus 5.6° vs Stanley 1.6°
    (`results/car/final_sim/`). Metrik osilasi KAK (> 1 Hz) tidak menangkapnya.
  - Di mobil, catat secara visual apakah ayunan ini muncul. Hitung juga RMS δ di bagian lurus dari `log.csv`.
- Simulator meremehkan error (~15 %), jadi angka mutlak di mobil diperkirakan lebih besar.

# Optimasi PPO-L vs Stanley k = 1.0: ringkasan (apa adanya)

Target: di lintasan nyata (sim preset car, 0.11 m/s, dengan noise, 10 seed noise) RMS CTE **dan** RMS HE detektor < Stanley
k = 1.0 (4.28 cm / 12.31°), lock ≥ Stanley (98.42 %), lulus KAK 100 %, osc maks ≤ 2°. Tabel lengkap: `opt_table.md`,
plot: `pareto_cte_he.png`, kurva training: `training.png`.

## Yang dikerjakan

1. **Sinyal detektor bersih.** `CarEnv` menjalankan `LaneFinish` kedua (state max_jump sendiri) pada stiker terlihat tanpa
   noise/spike → `cte_det0`, `he_det0`, `alpha_det0` (+ `lock_det0`) di info dan log. Opsi `err_source` ∈ {geo, det_clean,
   mix} dan `cte_cost_source` ∈ {geo, det_clean}, default `geo`. Uji `tests/test_det_clean.py`: dengan noise nol det_clean ==
   cte_meas/he_meas (5145 langkah lock). Tidak ada bilangan acak tambahan: evaluasi ulang c3_s1 dan Stanley k = 1 di lintasan
   nyata **identik per baris** dengan `results/car/final` (`identity.json`). Training singkat c3 dan toy menghasilkan bobot dan
   history identik. Uji lama (test_car, test_optionB, test_deploy) lulus.
2. **Cost HE generik** (`ppo_lagrangian.py --he-cost-mode quad|ind`): critic, GAE, λ_he dan PID sendiri. Advantage
   (A_R − Σ λ_i A_i)/(1 + Σ λ_i). J_he = rata-rata c_he per langkah per episode, c_he = (he_det0/10°)².
   Batas dari Stanley k = 1.0 di distribusi training car_opt (300 episode, `costs_car_opt.json`), dikali 0.95:
   **d_L = 13.9** (J_C Stanley 14.63), **d_he = 1.976** (J_he Stanley 2.080 ≈ HE 14.4°), varian c: 0.9 × d_he = **1.778**.
3. **Preset `car_opt`**: 50 % S-curve (lurus 0.2–0.5 → R 0.8–1.2 → R 0.5–0.8 berlawanan → lurus 0.5–0.9 m, panjang 2.5–3.5 m)
   + 50 % path acak car_final. R_min nyata training: 58 % di 0.5–0.8 m; S-curve 0.50–0.80 m (median 0.63) (`distribution.md`).
4. **Training** (basis c3: symmetric, obs v3, w_dact 100, cost lock; semua err_source = det_clean, tanpa cost CTE kedua),
   3 seed × 2 juta langkah: a = bobot reward c3 tanpa cost HE; b = reward CTE + w_dact + progres, cost HE d_he 1.976;
   c = b dengan d_he 1.778. Pemilihan checkpoint di set validasi car_opt (60 path, seed 98000+, berpasangan dengan
   Stanley k = 1).

## Hasil

| | RMS CTE [cm] | RMS HE [°] | lock [%] | osc maks [°] | lulus KAK | target |
|---|---|---|---|---|---|---|
| Stanley k = 1.0 | 4.28 | 12.31 | 98.42 | 0.22 | 100 % | – |
| PPO-L c3 (lama) | 2.92 ± 0.23 | 14.08 ± 0.49 | 98.53 | 1.23 | 100 % | tidak (HE) |
| **car_opt_a** (terpilih validasi) | **3.81 ± 0.23** | **12.14 ± 0.61** | 98.46 | 5.38 | 93 % (seed terburuk 90 %) | **tidak** (lulus, osc) |
| &nbsp;&nbsp;a_s2 | 3.49 | 12.17 | 98.44 | 0.88 | 100 % | ya |
| car_opt_b | 5.55 ± 0.30 | 11.92 ± 1.41 | 98.55 | 3.53 | 0 % | tidak (CTE, lulus, osc) |
| car_opt_c | 5.73 ± 0.24 | 11.12 ± 1.11 | 98.52 | 3.49 | 0 % | tidak (CTE, lulus, osc) |

**Target TIDAK tercapai sebagai rata-rata 3 seed.**
- `car_opt_a` adalah varian pertama yang rata-ratanya di bawah Stanley k = 1 di **kedua** metrik (CTE −0.47 cm, HE −0.17°).
  Mengganti error geometris dengan detektor bersih memindahkan titik PPO-L dari "CTE bagus / HE buruk" (c3) ke daerah yang
  mendominasi k = 1 di CTE–HE. Tetapi 2 dari 3 seed (s1, s3) berosilasi 5.1–5.4° di sebagian seed noise dan gagal KAK di 10 %.
- **Satu policy, `runs/car_opt_a_s2/val_best.pt`, memenuhi semua kriteria di lintasan nyata**: CTE 3.49, HE 12.17, lock 98.44,
  osc maks 0.88°, lulus 100 %. Ini juga satu-satunya checkpoint yang lulus syarat validasi. Namun di **set uji 40 path**
  HE-nya 17.47° vs Stanley 17.41° (kalah 0.06°), walaupun CTE (4.64 vs 5.34) dan tingkat lulus (60 % vs 42 %) lebih baik.
  Keunggulan HE-nya di lintasan nyata kecil (0.14°) dan belum terbukti umum.
- **Cost HE (b, c) gagal.** HE turun (c: 11.1°), tetapi CTE naik ke 5.5–5.7 cm sehingga tidak ada episode yang lulus KAK
  (CTE > 5). Di training batasan HE **terlalu terpenuhi** (J_he akhir 1.37–1.65 < d_he, λ_he → 0), dan policy tetap di offset
  CTE tunak di tikungan dengan setir sering jenuh 25°. Tanpa suku heading di reward dan dengan w_dact 100, PID λ_he
  (kp 1, ki 0.2) mendorong HE terlalu jauh di awal, lalu policy tidak kembali ke CTE kecil setelah λ_he turun.
- **Validasi lebih sulit dari lintasan nyata** (Stanley k = 1 hanya lulus 67 %). Banyak checkpoint gagal syarat validasi
  karena osilasi > 2° di path S-curve tajam, sehingga pemilihan untuk b dan c jatuh ke checkpoint awal (ckpt_0025).
  Skor "% path CTE DAN HE < Stanley" hampir selalu 0–20 %.

## Saran langkah berikut (belum dijalankan)

- Lanjutkan dari varian a (paling dekat target). Masalah utamanya kestabilan antar seed: tambah seed, dan/atau tambahkan
  batasan osilasi (cost pada |Δa| tinggi atau indikator pembalikan setir) alih-alih w_dact saja.
- Bila cost HE tetap dipakai: pertahankan suku CTE yang kuat, pakai PID λ_he yang lebih lambat (kp ~0.1, ki ~0.02), dan
  d_he = 1.0× Stanley (bukan 0.9–0.95×), karena batas yang lebih ketat dari Stanley langsung mengorbankan CTE.
- Tahap 5 (kecepatan) tidak dikerjakan.

# Opt2: kestabilan PPO-L (basis car_opt_a) dengan CAPS / filter orde-1: ringkasan (apa adanya)

Tabel lengkap: `opt2_table.md`, plot: `pareto_cte_he.png`. Run: `runs/car_opt2_<varian>_s<seed>`.

## Yang dikerjakan

- **CAPS** (Mysore dkk. 2021) di loss PPO, default mati. Opsi: `--caps-t`, `--caps-s`, `--caps-sigma` (0.05, satuan observasi
  ternormalisasi).
  - L_T = ‖μ(o_t) − μ(o_{t+1})‖², dengan o_{t+1} = observasi berikutnya dari rollout (sebelum reset).
  - L_S = ‖μ(o) − μ(o + ε)‖², dengan ε ~ N(0, σ) per komponen.
- **Filter orde-1** `act_filter_beta`, default 0:
  - Rumus: δ_cmd = δ_prev + β(a δ_max − δ_prev).
  - δ_prev = perintah akhir langkah sebelumnya (setelah "tahan saat lock hilang"), di env (`CarEnv.rl_command`) dan di deploy
    (`deploy/rl_steer.py`). β dibaca dari .npz, sehingga npz lama tetap tanpa filter.
  - `test_deploy` dengan β 0.3 cocok sampai 3.3e-9 rad.
- **Preset lama identik:** training singkat c3/toy menghasilkan bobot dan history identik, dan evaluasi ulang c3_s1 serta Stanley
  k = 1 identik per baris.
- **Basis** = car_opt_a: det_clean, w_psi 1, w_alpha 1, w_e 2, w_dact 100, tanpa cost HE, d_L 13.9.
  - Screening: 6 varian × 2 seed (CAPS λ_T ∈ {0.5, 2} × λ_S ∈ {0.5, 2}, filter β ∈ {0.3, 0.5}).
  - Varian terbaik menurut **validasi saja** adalah **t05s05** (CAPS λ_T 0.5, λ_S 0.5). Ia seri dengan t05s2 di % path
    (42.5 %) dan menang tipis di RMS CTE validasi (4.41 vs 4.42). Varian ini ditambah seed 3–5 sehingga totalnya 5 seed.
  - Aturan pemilihan checkpoint SAMA dengan car_opt. Lintasan nyata dan set uji tidak dipakai untuk memilih.

## Hasil: lintasan nyata (sim, 0.11 m/s, 10 seed noise)

| | RMS CTE [cm] | RMS HE [°] | lock [%] | osc maks [°] | lulus |
|---|---|---|---|---|---|
| Stanley k = 1.0 | 4.28 | 12.31 | 98.42 | 0.22 | 100 % |
| car_opt_a (lama, 3 seed) | 3.81 ± 0.23 | 12.14 ± 0.61 | 98.46 | 5.38 | 93 % |
| **car_opt2_t05s05 (5 seed)** | **4.07 ± 0.08** | **12.32 ± 0.26** | 98.48 | **0.25** | **100 %** |
| &nbsp;&nbsp;s1 / s2 / s3 / s4 / s5 | 3.97 / 4.05 / 4.13 / 4.20 / 4.02 | 12.12 / 12.21 / 12.18 / **12.83** / 12.27 | 98.45–98.51 | 0.20–0.25 | 100 % |

- **Kestabilan: tercapai.** Kelima seed punya osc maks 0.20–0.25° (dulu 5.4°), lulus KAK 100 %, lock ≥ Stanley, dan δ maks
  14.4° (dulu 21.7°). Antar seed jauh lebih seragam: std CTE 0.08 cm (dulu 0.23), std HE 0.26° (dulu 0.61).
- **CTE: tercapai.** 4.07 vs 4.28 cm, dan kelima seed lebih kecil dari Stanley.
- **HE rata-rata: TIDAK tercapai, meleset 0.01°** (12.32 vs 12.31). Empat dari lima seed punya HE < Stanley (12.12–12.27).
  s4 (12.83°) menarik rata-rata ke atas. Selisih 0.01° jauh di bawah variasi antar seed noise (std Stanley 0.21°), jadi secara
  statistik PPO-L dan Stanley **setara** di HE, bukan lebih baik.
- Jadi target lengkap (semua seed osc ≤ 2° DAN rata-rata seed menang CTE dan HE, lock ≥, lulus 100 %) **belum tercapai**, kurang
  0.01° di HE.

## Set uji 40 path

t05s05 (5 seed): CTE 5.25 ± 0.07 vs 5.34, HE 17.22 ± 0.20 vs 17.41, lulus 43 % vs 42 %, osc maks 0.29°. Lock 98.68 vs 98.71 %
(kurang 0.03 poin persen), jadi kriteria lock yang ketat tidak terpenuhi. CTE dan HE rata-rata lebih baik dari Stanley di set uji,
tetapi margin CTE kecil (0.09 cm), dan per seed s3 kalah CTE dan s4 kalah HE.

## Varian lain (2 seed, tidak dipilih validasi; hanya informasi)

- **Kurang halus:** CAPS kuat (t2s2) menaikkan HE ke ~15°. Filter β 0.3 / 0.5 memberi CTE dan HE terbaik di lintasan nyata
  (f03: 3.79 / 11.94, memenuhi target rata-rata 2 seed). Namun di validasi hanya 1 dari 2 seed yang lulus syarat, variasi antar
  seed besar (CTE 3.44–4.14), dan osilasinya lebih besar (0.5–0.8°).
- **Tidak dipakai:** memilih f03 karena hasil lintasan nyatanya berarti memakai lintasan nyata untuk pemilihan, jadi tidak
  dilakukan.

## Catatan

- Selisih terhadap Stanley sekarang kecil: CTE −0.2 cm, HE ±0.1°. Simulator meremehkan error mobil (~15 %), jadi di mobil kedua
  kontroler kemungkinan tidak bisa dibedakan secara meyakinkan dengan 3 run. Keunggulan utama CAPS adalah setir yang halus dan
  konsisten antar seed, bukan akurasi yang jauh lebih baik.
- Bagian protokol uji mobil (`results/car/final/final_summary.md` bagian 9) masih memakai opt_a_s2. Bila policy CAPS ingin ikut
  diuji, ekspor salah satu seed t05s05 (pilih dengan validasi, mis. seed dengan skor validasi tertinggi) dengan
  `tools/export_policy_npz.py`.

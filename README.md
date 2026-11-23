# Safe RL (PPO-Lagrangian) untuk Visual-Servoing Path Following dengan Batasan FOV

Port Python dari simulasi MATLAB paper Ramadhan dkk. (*Visual-Servoing Path-Following Control with
FOV Constraints Using BLF*), dengan kontroler BLF diganti policy PPO-Lagrangian dan Stanley sebagai
pembanding. Penurunan metodenya ada di dokumen "Penurunan Kontroler Safe RL (PPO-Lagrangian)".

## Instalasi

```bash
pip install numpy scipy matplotlib gymnasium torch
```

## Alur kerja

```bash
# 1. Training (preset paper: ~10 menit di CPU 2 core untuk 1.5 juta langkah)
python ppo_lagrangian.py --preset paper --total-steps 1500000 --out runs/paper

# 2. Tuning gain Stanley pada path acak (agar perbandingan adil)
python tune_stanley.py --preset paper --out results/paper

# 3. Evaluasi di path paper + plot + speed sweep
python evaluate.py --ckpt runs/paper/best.pt --preset paper --ke 12 --out results/paper
python evaluate.py --ckpt runs/paper/best.pt --preset paper --ke 12 --noise --out results/paper_noise

# 4. Video animasi (MP4 butuh ffmpeg; akhiri --out dengan .gif bila tidak ada ffmpeg)
python animate.py --ckpt runs/paper/best.pt --ke 12 --out results/paper/animation.mp4
python animate.py --ckpt runs/paper/best.pt --ke 12 --follow --out results/paper/animation_follow.mp4
python animate.py --ckpt runs/paper/best.pt --ke 12 --v 15 --out results/paper/animation_v15.mp4
```

## Opsi lanjutan (semua default = perilaku lama)

| Opsi | Di mana | Fungsi |
|---|---|---|
| `blind_when_out_of_fov` / `--blind` | `EnvConfig`, `ppo_lagrangian.py`, `evaluate.py`, `animate.py`; MATLAB `P.blind_when_out_of_fov` | Bila \|α\| ≥ ᾱ, ψ, α, ct, psi_la ditahan di nilai valid terakhir (RL **dan** Stanley). Evaluasi yang adil |
| `e_max` / `--e-max` | `EnvConfig`, `ppo_lagrangian.py` | Cost kedua `c_e = 1[\|ct\| ≥ e_max]` di `info["cost_e"]`, dengan critic, GAE, dan λ_e sendiri |
| `--cost-limit-e` | `ppo_lagrangian.py` | d_e = langkah \|ct\| ≥ e_max yang diizinkan per episode (default 20 ≈ Stanley di toy) |
| `--no-fov-terminate` | `ppo_lagrangian.py` | Training tanpa terminasi saat garis keluar FOV; pelanggaran hanya lewat cost |
| `--c-term`, `--fail-penalty` | `ppo_lagrangian.py` | Cost terminal dan penalti gagal |
| `--lambda-mode pid --kp --ki --kd` | `ppo_lagrangian.py` | PID-Lagrangian (Stooke dkk., 2020) untuk λ dan λ_e |

Metrik evaluasi tambahan: `rms_ct_sharp` / `rms_ct_other` (CTE dalam ±ρ dari bagian path dengan
R < R kritis FOV = ρ / (2 sin ᾱ) vs sisanya) dan `ct_exceed_steps` (langkah \|ct\| ≥ e_max).
Jalankan setiap evaluasi dua kali, tanpa dan dengan `--blind`:

```bash
python evaluate.py --ckpt runs/toy_BC_pid/best.pt --preset toy --ke 3 --out results/toy_BC_pid
python evaluate.py --ckpt runs/toy_BC_pid/best.pt --preset toy --ke 3 --blind --out results/toy_BC_pid_blind
```

## v3: error absolut, antisipasi kelengkungan, ρ kecil (preset toy)

### Fitur baru (semua default = perilaku lama; `results/toy_check` identik dengan baseline)

| Fitur | Opsi | Isi |
|---|---|---|
| D. Error absolut | `err_norm="abs"`, `e_ref=0.03`, `psi_ref_deg=10`, `err_shape` / `--err-norm abs --e-ref --psi-ref-deg --err-shape` | Penalti `w_e·f(ct/e_ref) + w_psi·f(ψ/ψ_ref)`, f = x² (`quad`) atau \|x\| + x² (`lin_quad`, gradien tidak hilang dekat 0; hanya di-smoke-test) |
| E. Kelengkungan | `obs_version=2` / `--obs-version 2` | Observasi ke-8: `kappa_la/kappa_max` |
| F. ρ kecil | `--rho 0.25` (override parameter kendaraan) | Varian fisik terpisah |
| Env evaluasi dari checkpoint | otomatis | `evaluate.py`, `animate.py`, `compare_variants.py`, `analysis_steady_state.py` memakai `cfg_overrides` checkpoint (termasuk `rho`) dengan `terminate_on_fov_loss=False`. Stanley memakai parameter fisik yang sama dengan observasi default. `tune_stanley.py` menerima `--rho` / `--ckpt` |

**Konvensi tanda dan normalisasi yang baru:**
- `kappa_la = wrap(heading[ρ_idx] − heading[idx]) / (s[ρ_idx] − s[idx])` (0 bila ds ≤ 1e-6). Tandanya **+ = path berbelok ke kiri**, sama dengan α, ψ_err, e_y. Dinormalisasi dengan `kappa_max = tan(δ_max)/L` nominal (toy: 3.45 1/m).
- Observasi v2 = 7 observasi lama (urutan tidak berubah) + `kappa_la/kappa_max` **di akhir**. Mirror v2 = `[-1,-1,-1,-1,-1,-1, 1, -1]`, dan κ ikut berganti tanda.
- Noise κ: `obs_noise_kappa_frac·kappa_max` (default 0.05). Diambil **setelah** 4 noise lama, sehingga aliran RNG v1 tidak berubah. Mode buta juga menahan κ.
- `err_norm="abs"`: ct dalam meter dibagi `e_ref`, ψ dalam derajat dibagi `psi_ref_deg`. Mode `"rho"` (lama): ct/ρ dan ψ dalam radian.
- Checkpoint menyimpan `obs_version`. File `.mat` menyimpan `obs_version`, `mirror`, dan `obs_names` sesuai versi. MATLAB: `P.obs_version` di `params_*.m`, dan `main_compare.m` berhenti dengan error jelas bila tidak cocok.

### Cara menjalankan

```bash
C="--preset toy --symmetric --total-steps 1500000 --seed 1 --threads 1 --no-fov-terminate --blind --lambda-mode pid --kp 0.1 --ki 0.02"
D="--err-norm abs --e-ref 0.03 --psi-ref-deg 10"; E="--obs-version 2"; B="--e-max 0.04 --cost-limit-e 20"
python ppo_lagrangian.py $C $D $E $B --w-dact 10             --out runs/toy_v3_CDEB_wd10    # ρ = 0.35
python ppo_lagrangian.py $C $D $E $B --w-dact 10 --rho 0.25 --out runs/toy_v3_CDEBF_wd10   # ρ = 0.25 (fisik!)
python tune_stanley.py --preset toy --rho 0.25 --out results/toy_v3/stanley_rho025          # ke_best = 1.5
python compare_v3.py --out results/toy_v3      # CSV, markdown, plot; v ∈ {0.42, 0.6, 0.84} × noise × blind
python export_policy_mat.py --ckpt runs/toy_v3_CDEB_wd10/best.pt  --out matlab/policy_toy_v3.mat
python export_policy_mat.py --ckpt runs/toy_v3_CDEBF_wd10/best.pt --out matlab/policy_toy_v3_rho025.mat
```
Rantai ablation memakai `--w-dact 3` (setelan toy lama). MATLAB: `PRESET = 'toy_v3'` atau `'toy_v3_rho025'` di `main_compare.m`.

### Hasil ablation (path uji, v = 0.6 m/s, **dengan noise**, blind = tidak, 1 seed)

"CTE tajam" = posisi kendaraan dalam 0,3 m dari titik path dengan R < R_krit = 0,340 m (R_krit base dipakai untuk
semua varian). Tabel lengkap (3 kecepatan × noise × blind): [results/toy_v3/ablation_v3.md](results/toy_v3/ablation_v3.md).

| Varian | CTE (cm) | CTE tajam | CTE lain | ψ (°) | max\|α\| (°) | Langgar FOV | Δδ (°/langkah) |
|---|---|---|---|---|---|---|---|
| Stanley ρ=0.35, ke=3 | 2.80 | 6.22 | 1.29 | 4.68 | 54.5 | 46 | 4.60 |
| Stanley ρ=0.25, ke=1.5 | 4.33 | 8.25 | 3.00 | 4.95 | 57.3 | 54 | 2.68 |
| base (`runs/toy`) | 4.45 | 10.15 | 2.77 | 7.48 | 8.0 | 0 | 1.23 |
| C | 5.43 | 10.86 | 4.09 | 7.56 | 12.9 | 0 | 1.47 |
| C+D | 1.29 | 3.24 | 0.41 | 3.21 | 24.8 | 0 | 2.17 |
| C+D+E | 1.84 | 4.39 | 0.86 | 3.49 | 22.9 | 0 | 2.20 |
| C+D+E+B | 1.04 | 2.59 | 0.37 | 2.61 | 28.7 | 0 | 2.18 |
| C+D+E+B+F | 0.99 | 2.38 | 0.43 | 2.28 | 18.0 | 0 | 1.98 |
| *C+D (w_e = w_psi = 0.5)* | 2.26 | 5.54 | 1.02 | 4.51 | 17.4 | 0 | 1.53 |
| *C+D+E+B (w = 0.5)* | 1.60 | 3.95 | 0.64 | 3.41 | 23.9 | 0 | 1.74 |
| *C+D+E+B (w_dact = 6)* | 1.53 | 3.78 | 0.60 | 3.37 | 24.8 | 0 | 1.58 |
| ***C+D+E+B (w_dact = 10)*** | 0.98 | 2.15 | 0.57 | 2.78 | 30.8 | 0 | **1.11** |
| *C+D+E+B+F (w_dact = 6)* | 0.62 | 1.47 | 0.27 | 1.80 | 22.5 | 0 | 1.60 |
| ***C+D+E+B+F (w_dact = 10)*** | 0.87 | 2.03 | 0.43 | 2.25 | 21.2 | 0 | **1.03** |

**Mode buta (blind = ya):** Stanley **gagal** (keluar garis) di ketiga kecepatan, baik ρ = 0.35 maupun 0.25,
dengan CTE 9.1 cm (ρ = 0.35, v = 0.6). Semua varian PPO-L selesai dengan metrik yang sama seperti tanpa mode buta,
karena garisnya tidak pernah keluar FOV, kecuali C+D+E+B (w_dact = 10) di v = 0.84.

### Kriteria keberhasilan

| Kriteria | Hasil |
|---|---|
| 0 pelanggaran FOV di v nominal, tanpa/dengan noise | **Tercapai** untuk semua varian PPO-L |
| CTE bagian lain ≤ 1.5 cm (dari 2.8) dan ψ turun dari 7.3° | **Tercapai** untuk semua varian dengan D: CTE lain 0.27–0.86 cm, ψ 1.8–3.5° |
| RMS Δδ ≤ 1.5°/langkah dengan noise | **Tidak tercapai** di rantai ablation (`w_dact = 3`: 2.0–2.2°). Ini bukan limit cycle: tanpa noise Δδ hanya 0.3–0.4°, tidak ada saturasi, dan arah steering berbalik di 1–3% langkah. Dengan noise sekitar 62% langkah berbalik arah: noise ct (1 cm) diperkuat oleh gain CTE yang lebih tinggi. **Tercapai** setelah `w_dact = 10` (1.11° dan 1.03°); `w_dact = 6` belum cukup (1.58° dan 1.60°) |
| Stanley di mode buta | Gagal di semua kecepatan yang diuji |

### Kesimpulan

- **D (error absolut) adalah perbaikan utama.** CTE turun dari 5.4 ke 1.3 cm, CTE lain dari 4.1 ke 0.4 cm, dan ψ dari 7.6° ke 3.2°. Penalti lama (ct/ρ)² hampir tidak terasa untuk error beberapa cm. Skala bobot penting: dengan w = 0.5 hasilnya jauh lebih lemah (2.3 cm).
- **C saja memperburuk** (4.4 → 5.4 cm). Tanpa terminasi FOV, λ FOV tetap tinggi (sekitar 14) karena batasannya aktif (J_C ≈ d), dan tidak ada yang mendorong presisi. PID-Lagrangian **tidak** membuat λ FOV turun: di semua run v3 nilainya bertahan di 13–23.
- **E (κ) tidak membantu pada seed ini** (C+D 1.29 → C+D+E 1.84 cm). Efeknya mungkin tertutup variasi antar-seed; belum terbukti.
- **B (cost CTE) membantu** (1.84 → 1.04 cm). λ_e tinggi di awal (sekitar 24), lalu turun ke 0 setelah J_E (sekitar 11) berada di bawah d_e = 20. λ_e konvergen dan tidak terus naik; batasannya membentuk policy selama training lalu menjadi tidak aktif.
- **F (ρ = 0.25)** sedikit menurunkan CTE (1.04 → 0.99), tapi yang lebih penting **memperbesar margin FOV** (max|α| 28.7° → 18.0°) dan robust di v = 0.84. Dengan `w_dact = 6`, CTE-nya terbaik (0.62 cm).

**Trade-off:**
- *α yang dipakai:* semua varian D memakai jauh lebih banyak FOV (18–31° dari 31°, sebelumnya 8°). C+D+E+B (w_dact = 10) mencapai 30.8°, hampir di batas, dan **melanggar FOV 9–10 langkah di v = 0.84**. Varian F tetap ≤ 25°, tanpa pelanggaran di semua kecepatan.
- *Kehalusan:* presisi lebih tinggi berarti lebih sensitif terhadap noise. Perlu `w_dact = 10` untuk ≤ 1.5°/langkah, dengan sedikit kenaikan CTE tajam di varian F (1.47 → 2.03 cm).
- *Kecepatan:* semua varian PPO-L selesai di 0.42–0.84 m/s, dengan CTE lain ≤ 1 cm.

**Rekomendasi:**
- **C+D+E+B+F (w_dact = 10)** memenuhi semua kriteria di semua kecepatan. Syaratnya, pipeline kamera nyata **harus memakai ρ = 0.25 m** (α, ψ_la, κ diukur di titik 25 cm), dan titik itu harus tetap terlihat kamera.
- Bila ρ tidak bisa diubah, pakai **C+D+E+B (w_dact = 10)**, tapi kecepatan dibatasi di bawah sekitar 0.8 m/s.
- Semua angka di atas dari **1 seed**. Selisih kecil, misalnya peran E, perlu dikonfirmasi dengan 2–3 seed.

**MATLAB:** `policy_toy_v3.mat` + `params_toy_v3.m`, dan `policy_toy_v3_rho025.mat` + `params_toy_v3_rho025.m`.
Uji kesetaraan Python vs MATLAB R2025b (tanpa noise, blind = 0/1, Stanley dan policy): jumlah langkah sama,
max |Δx|, |Δct|, |Δα| ≤ 1.2e-7.

## File

| File | Isi |
|---|---|
| `config.py` | Parameter kendaraan, reward, cost, domain randomization. Preset `paper` dan `toy` |
| `path_utils.py` | Path pchip dari waypoint, `findPointAtDistanceOnPath` (port MATLAB), generator path acak |
| `fov_env.py` | Environment Gymnasium (CMDP). Cost di `info["cost"]` |
| `controllers.py` | Stanley (sama dgn MATLAB), wrapper policy RL, `run_episode` |
| `ppo_lagrangian.py` | PPO-Lagrangian single-file (Bagian 5–6 dokumen) |
| `tune_stanley.py` | Grid search gain `ke` Stanley |
| `animate.py` | Video MP4/GIF: kendaraan, wedge FOV, look-ahead point, jejak, waypoint, grafik α & cross-track |
| `evaluate.py` | Metrik + plot ala MATLAB (comparison, snapshots FOV, phase portrait, speed sweep, training) |
| `compare_v3.py` | Ablation v3 (toy): tabel CSV/markdown + plot di `results/toy_v3/` |
| `car_model.py` | Kamera mobil asli (K, D, `bev.yaml`): `visible(X, Y)`, remap BEV, ekstraksi stiker, lintasan nyata |
| `lane_obs.py` | **Numpy saja (bisa di Pi)**: tiruan `LaneDetector._finish` + pembentuk observasi RL dari `LaneResult` |
| `car_env.py` | `CarEnv` (preset `car`), `make_env`, `PiStanley`, `run_car_episode` |
| `validate_car.py` | Validasi & identifikasi sistem Stanley sim vs log mobil asli → `results/car/validation/` |
| `tools/visual_odometry.py` | Kecepatan & laju yaw nyata dari `video.mp4` + `bev.yaml` (untuk run berikutnya) |
| `tests/test_car.py` | Uji kesetaraan dengan kode Pi + smoke test `CarEnv` |
| `evaluate_car.py` | Tuning k Stanley (path acak) + tabel KAK di lintasan nyata → `results/car/` |
| `tools/export_policy_npz.py` | Checkpoint → `deploy/models/*.npz` (+ salin `lane_obs.py` ke `deploy/`) |
| `tools/export_car_mat.py` | Lintasan, kamera, dan log referensi untuk uji kesetaraan MATLAB |
| `deploy/` | Kode untuk Raspberry Pi (`rl_steer.py`, patch `stanley_field.py`), lihat `deploy/README.md` |
| `tests/test_deploy.py` | δ deploy (numpy) == δ simulator (< 1e-6) |
| `animate_car.py` | Animasi Stanley k=1 vs PPO-L di lintasan nyata (area pandang kamera, stiker terlihat, CTE & δ) → `results/car/animation_car*.mp4` |

## Preset `car`: simulator yang dikalibrasi ke mobil asli

Data: `data_real/data/real/` (atau `data/real/`, atau env `FOV_REAL_DATA`). Sumber kebenaran parameter:
`run_20261121_194506/config_used.yaml`, kecuali L = 0.135 m (diukur). Kode Pi tidak diubah. Fungsi Stanley, `speed_profile`,
`RateLimiter`, dan `analyze_run.osc_amp_deg` di-import langsung dari `pi_code/`.

```bash
python tests/test_car.py                     # kesetaraan dengan kode Pi + smoke test
python validate_car.py --stage all           # fit tahap A (dinamika), B (noise), C (Monte Carlo + plot)
python validate_car.py --stage b --select "M4_servo_ratio:photo@0.003:2"   # pilih model lalu ulang B
python validate_car.py --stage c
python tools/visual_odometry.py --run-dir <folder run> --calib-dir <folder calib>   # run baru
```

Preset lama tidak berubah: `evaluate.py` untuk `runs/toy/best.pt` (dengan dan tanpa noise) dan `runs/paper/best.pt`
menghasilkan `metrics.json` yang **identik byte demi byte** dengan sebelum perubahan. Training singkat toy (v1, dan v3
dengan semua opsi) menghasilkan history dan bobot identik. `FovPathEnv` menolak preset `car`, dan opsi mobil ditolak
untuk preset lama.

### Model

| Bagian | Isi (semua di `CarConfig`, `config.py`) |
|---|---|
| Kinematika | Titik poros depan (origin BEV) bergerak searah roda: `x += v cos(θ+δ)dt`, `θ += v sin δ / L dt` |
| Kecepatan fisik | `v(t) = v_ss (1 − e^{−(t−t0)/τ})` + fluktuasi OU. **Terpisah** dari `v_ref` di rumus Stanley (`speed_profile` Pi); perintah motor selalu 75 RPM (`rpm_min`) |
| Aktuator | RateLimiter Pi (state tidak disaturasi) → saturasi 25° → delay d → `δ_nyata = g_L δ` (δ>0) / `g_R δ` (δ<0) + offset |
| Kamera | `visible(X, Y)`: proyeksi lantai → piksel dengan K, D, H, di dalam 640×360 **dan** di daerah monoton model distorsi, + crop BEV |
| Detektor | Stiker 5.8 cm, periode 8.54 cm. Stiker yang terpotong tepi pandang tetap dihitung bila panjang terlihat ≥ 1.5 × lebar (filter aspek Pi), dengan pusat = rata-rata bagian terlihat. Noise per stiker + spike → `LaneFinish` (identik `_finish`, diuji pada 12 000 frame) |
| Lock | Lompatan CTE > 10 cm ditolak. Saat lock hilang, perintah ditahan. Hilang ≥ 8 frame berarti mobil berhenti; episode **gagal** kecuali di ujung lintasan |
| Observasi (`obs_mode="detector"`) | Layout v1/v2 FovPathEnv: ψ = he, ct = cte, α = asin(lookahead_lat/ρ), ψ_la = he, κ = 0, v/v_nom = 1 (tidak terukur di Pi) |
| Cost FOV RL | α geometris di ρ = 0.40 m dengan ᾱ = 30° (lihat temuan 2) |

### Temuan data (beberapa mengoreksi tabel tugas)

1. **Zona buta di garis tengah X < 0.17 m, bukan 0.10 m.** Angka 0.10 muncul karena polinomial distorsi (k3 = −0.78)
   "terlipat": titik yang jauh di luar bingkai terproyeksi kembali ke dalam gambar. Pojok gambar ada di rd 0.73–0.77,
   dekat batas lipatan 0.764, jadi model distorsi di pojok gambar tidak bisa diandalkan. `visible()` menolak r ≥ r_fold.
   Hasilnya sama persis dengan area valid di gambar BEV Pi (hanya "sayap" artefak yang dibuang).
2. **ᾱ efektif di ρ = 0.40 m adalah +30.1° (kiri) / −32.6° (kanan), bukan 45°** (artefak yang sama). Di X = 0.40 m area
   terlihat Y ∈ [−0.257, +0.230] m. Cost FOV memakai ᾱ = 30° (sisi tersempit). Detektor memakai `visible()` sebenarnya.
3. **Skala BEV memampat di daerah jauh.** Jarak antar-stiker di BEV 8.3 cm di X 0.25–0.65 m, tetapi ~7 cm di X > 0.65 m
   (tag kalibrasi hanya di X 0.33–0.51 m, dan lantai berlipat di X ≈ 0.45 m). VO hanya memakai X ≤ 0.65 m.
   Detektor sim tidak meniru pemampatan ini (p1/p2 hampir selalu di daerah dekat).
4. **Kecepatan nyata berfluktuasi** (stick-slip/PID): VO dan encoder berkorelasi 0.67 (encoder terlambat ~4 frame).
   Skala encoder = 0.233 × `v_meas` (`mps_per_rpm` ~4.3× terlalu besar). Roda mulai berputar 0.49 s setelah armed,
   v_ss = 0.110 m/s, τ = 2.1 s, fluktuasi std 0.036 m/s.
5. **Waypoint foto berperspektif.** Jarak antar-stiker di foto 9.5 cm di awal dan ~8.1 cm di tengah (seharusnya konstan).
   **Spline dengan residu 1 cm memangkas kelengkungan** tikungan kanan dari −2.3 menjadi −1.3 1/m. Lintasan terpilih
   memakai residu 4 mm (`photo@0.003`, κ −1.8 1/m). Ini menurunkan J 6.81 → 6.15 dan membuat puncak error lebih mirip.
6. Bias statis awal (CTE +1.12 cm, HE −2.76°) dipakai sebagai pose awal (lateral −1.1 cm, heading +2.8°).
   Hipotesis alternatif "bias detektor" tersedia lewat `bias_cte` / `bias_he_deg`.

### Hasil identifikasi (`results/car/validation/fit.json`, `overlay.png`, `noise_residual.png`)

Tujuan fit: RMS beda sinyal yang dihaluskan (median 15 frame) sebagai fungsi **jarak tempuh**,
J = Δδ/1° + ΔCTE/1 cm + ΔHE/3° + |Δ jarak berhenti|/5 cm. Kecepatan sim = replay encoder × c_v, dt = dt log.

| Model (lintasan foto, d = 2) | Parameter bebas | J |
|---|---|---|
| M0 nominal (g = 1) | 0 | 9.31 |
| M1 gain simetris | 3 | 9.25 |
| M2 g_L, g_R bebas | 4 | 6.27 (g_R mentok batas 2.5 lalu 4.0 → tidak teridentifikasi) |
| **M4 servo linier, g_R = 3 g_L (rasio µs/° Pi)** | **3** | 6.81 (residu 1 cm) / **6.15 (residu 4 mm, terpilih)** |
| M3 M2 + offset roda | 5 | 6.38 (offset → 0) |

Parameter terpilih: **g_L = 0.554, g_R = 1.662** (servo nyata ~3.6 µs/° simetris), **s_off = +5.8 cm** (poros depan di depan
stiker pertama), **c_v = 0.976**, **d = 2**. Delay **tidak teridentifikasi**: ΔJ < 0.07 untuk d = 0..4, jadi latih dengan DR.
Sensitivitas ΔJ: g_L ±0.1 → +0.12/+0.35, g_R ±0.15 → +0.11/−0.07, s_off ±3 cm → +0.68/+0.94, c_v ±3% → +1.6/+2.2.
Noise: arah 4°, spike 5%/stiker/frame (posisi 1 cm, arah 20°).

| Metrik (Stanley k = 1.0) | Mobil asli | Sim replay (20 seed) | Preset `car` murni (20 seed) |
|---|---|---|---|
| RMS CTE terukur | **5.10 cm** | **4.43 ± 0.03** | 4.31 ± 0.08 |
| CTE maks / min | +17.3 / −10.9 | +13.5 / −10.9 | +12.5 / −10.5 |
| HE RMS | 13.6° | 12.6° | 12.4° |
| δ maks | 19.0° | 14.6° | 14.2° |
| Lock | 98.4% | 98.5% | 98.6% |
| Durasi / langkah | 24.6 s / 739 | 738 langkah | 24.4 ± 0.6 s |
| Osilasi δ > 1 Hz | 0.20° | 0.18° | 0.16° |
| Residu CTE std / p99 | 1.06 / 4.76 cm | 1.01 / 4.97 | |
| Residu HE std / p99 | 2.58° / 13.1° | 2.58° / 11.6° | |

Target ±1 cm dari 5.1 cm **tercapai** (selisih 0.67 cm). Dengan hipotesis bias detektor: 4.87 cm. Posisi dan bentuk puncak
kedua tikungan sejajar, tetapi **amplitudo puncak sim masih ~65–80% dari nyata** (HE tikungan kanan −20° vs −31°, δ maks 14.6°
vs 19°). Kemungkinan penyebabnya: geometri tikungan kanan masih kurang tajam (foto berperspektif, R ≈ 0.43 m dari waypoint
mentah), pemampatan BEV di daerah jauh tidak dimodelkan, dan δ awal di s 0.3–0.6 m (nyata ~8°, sim 2–5°) yang belum terjelaskan.

### Training PPO-L (preset `car_train`)

```bash
C="--preset car_train --symmetric --total-steps 2000000 --threads 1 --no-fov-terminate --blind --lambda-mode pid --kp 0.1 --ki 0.02 --cost-limit 15 --e-max 0.04 --cost-limit-e 50"
python ppo_lagrangian.py $C --seed 1 --out runs/car_v2_s1                                                    # varian v2
python ppo_lagrangian.py $C --err-norm abs --e-ref 0.03 --psi-ref-deg 10 --w-dact 10 --seed 1 --out runs/car_v2abs_s1   # v2 + error absolut
python evaluate_car.py tune && python evaluate_car.py eval     # -> results/car/kak_table.md, kak_eval.json, real_track_v*.png
```

| Bagian | Isi |
|---|---|
| Observasi (obs_version 3, 6 dim, **hanya keluaran detektor Pi**) | `[he/(π/4), α/30°, cte/0.10, δ_terkirim_sebelumnya/25°, a_prev, v/0.20]`, α = asin(clip(lookahead_lat/ρ)). Tanpa `psi_la`, κ, atau informasi path sebenarnya. Nilai ditahan saat lock hilang. Kode: `lane_obs.ObsBuilder` (dipakai juga di Pi) |
| Path training | `car_model.random_car_path`: lurus/busur acak 3–5 m, **R ≥ 0.4 m**, berstiker (fase acak). Lintasan nyata **tidak** dipakai |
| Domain randomization | delay 1–3 langkah (2 ± 1), g_L dan g_R masing-masing ×0.85–1.15, `v_real` U(0.08, 0.30) m/s (+ ramp & fluktuasi), noise detektor ×0.5–2, jitter dt 1.8 ms, pose awal ±4 cm / ±10° |
| Algoritma | Konfigurasi v2: policy simetris, `--no-fov-terminate --blind`, PID-Lagrangian (kp 0.1, ki 0.02), cost CTE kedua e_max = 0.04 m. Varian `car_v2abs` = v2 + error absolut (D) + w_dact 10. 2 juta langkah, 3 seed per varian |
| **Perubahan cost FOV** | v2 memakai c = 1[\|α\| ≥ 0.9 ᾱ]. Di mobil ini batasan itu **mustahil dipenuhi**: di R = 0.4 m, α geometris = asin(ρ/2R) = 30° = ᾱ walaupun mobil tepat di garis. Run pertama menunjukkan J_C ≈ 50 dengan d = 1, λ ≈ 100, dan hanya 0–11% episode selesai, sehingga dihentikan. Detektor memakai stiker terdekat (X 0.17–0.35 m), bukan titik di ρ, jadi kegagalan fisik adalah **lock hilang**. Preset `car_train` memakai `fov_cost_mode="lock"`: c = 1[frame tanpa lock] dengan d = 15 (Stanley di path acak: 15 frame tanpa lock per episode selesai). `car_config` juga `terminate_on_fov_loss=False` (gagal = lock hilang ≥ 8 frame) |
| d_e | 50 langkah \|ct\| ≥ 4 cm per episode. Episode mobil 300–1900 langkah, jadi nilai default 20 terlalu ketat |
| Stanley tuned | Grid k di path acak training (150 episode/k, DR penuh): pilih k dengan tingkat selesai ≥ terbaik − 3 poin, lalu RMS CTE terkecil → **k = 0.5** (selesai 85%, k = 1: 75%, k = 2: 63%). `results/car/stanley_tuning.json` |

**Kurva training (`results/car/training.png`): batasan TIDAK terpenuhi secara rata-rata.** J_C ≈ 20 (d = 15) dan J_E ≈ 100
(d_e = 50) hampir sepanjang training, sementara λ dan λ_e naik linier tanpa konvergen. Proporsi episode selesai di path acak
~0.8. Path acak R ≥ 0.4 m + DR lebih sulit dari lintasan nyata, sehingga d dan d_e yang dikalibrasi dari Stanley terlalu
ketat untuk distribusi training. `best.pt` diambil dari iterasi yang kebetulan memenuhi kedua batasan (5–35 dari 488
iterasi, di 1.4–1.8 juta langkah). Seleksi ini berisik karena tiap iterasi hanya berisi beberapa episode.

### Hasil KAK di lintasan nyata (simulasi, `results/car/kak_table.md`)

Lintasan nyata terpilih (`photo@0.003`, pose awal hasil validasi), metrik dari `pi_code/analyze_run.metrics` + `kak_check`.
PPO-L: mean ± std antar 3 seed training (tiap seed rata-rata 5 seed noise). Stanley: deterministik / antar seed noise.
Semua run **selesai** (stiker terakhir tercapai) di semua skenario.

| Dengan noise | v [m/s] | RMS CTE [cm] | δ maks [°] | osc > 1 Hz [°] | lock [%] | lulus KAK |
|---|---|---|---|---|---|---|
| Stanley k = 1.0 (mobil) | 0.11 / 0.20 / 0.30 | 4.31 / 4.20 / 4.09 | 15.3 / 14.2 / 14.6 | 0.16 / 0.22 / 0.22 | 98.8 / 97.8 / 97.2 | ya |
| Stanley k = 0.5 (tuned) | 0.11 / 0.20 / 0.30 | 5.74 / 5.53 / 5.27 | 17.8 / 15.3 / 15.8 | 0.53 / 0.56 / 0.46 | 98.5 / 97.8 / 96.8 | **tidak** (CTE > 5) |
| PPO-L car_v2 | 0.11 / 0.20 / 0.30 | 3.35 ± 0.18 / 3.19 ± 0.22 / 3.07 ± 0.14 | 21.6 / 20.3 / 20.3 | 1.38 / 1.51 / 1.01 | 98.5 / 97.8 / 97.1 | ya |
| PPO-L car_v2abs | 0.11 / 0.20 / 0.30 | 3.48 ± 0.20 / 3.24 ± 0.20 / 3.12 ± 0.21 | 19.7 / 19.4 / 18.7 | 0.81 / 0.86 / 0.77 | 98.5 / 97.7 / 97.0 | ya |

Tanpa noise polanya sama (PPO-L 2.9–3.3 cm, Stanley k = 1 4.0–4.2 cm). Tabel lengkap ada di `kak_table.md`.

Interpretasi (jujur):
- **PPO-L menurunkan RMS CTE ~20–25% dari Stanley k = 1** (3.1–3.5 vs 4.1–4.3 cm), dan error geometris sebenarnya
  ~40% (1.2–1.5 vs 2.3–2.5 cm). Bayarannya: setir lebih aktif. Osilasi > 1 Hz 0.8–1.5° vs 0.2°, δ maks ~20° vs ~15°,
  dan sinyal δ lebih "berduri" (`real_track_v0.11.png`). Kriteria osilasi KAK (≤ 5°) tetap terpenuhi dengan margin besar.
- **Simulator optimistis.** Stanley k = 1 di sim 4.3 cm, di mobil asli 5.10 cm (rasio ~1.18), dan puncak error sim hanya
  65–80% dari nyata. Jika rasio yang sama berlaku untuk PPO-L, perkiraan di mobil ≈ 3.7–4.1 cm. Ini belum terbukti.
- Stanley "tuned" (k = 0.5) memaksimalkan tingkat selesai di path acak yang lebih sulit, tetapi di lintasan nyata **lebih
  buruk** dari k = 1. **Diralat oleh sapuan k di bawah:** di lintasan nyata Stanley k ≥ 2 mengalahkan semua varian PPO-L.
- Varian `car_v2abs` (mean 3 seed: 3.12–3.48 cm) sedikit kalah CTE dari `car_v2` (3.07–3.35 cm) tetapi setirnya lebih halus
  (osc 0.8° vs 1.0–1.5°). File deploy memakai satu policy, `runs/car_v2abs_s2/best.pt`, yang di evaluasi ini sedikit di atas
  rata-rata variannya (3.13 cm). Angka utama di README adalah rata-rata 3 seed.
- Respons di luar distribusi: dari CTE +8 cm / mobil menyerong 21° (keadaan di log nyata), PPO-L membelok ke garis lebih
  agresif (+9.8°) daripada Stanley (−2.8°). Di sim keduanya kembali ke garis tanpa melewatinya dan lock tetap 99%.

### Lanjutan: sapuan Stanley & batas cost feasible (`results/car/feasible/`, `analysis_car_feasible.py`)

```bash
python analysis_car_feasible.py sweep                       # Stanley k 0.5-3.0 di lintasan nyata vs PPO-L
python analysis_car_feasible.py sweep_extra --ks 4,5,6      # di luar rentang (file terpisah)
python analysis_car_feasible.py costs                       # J_C, J_E di path acak training -> batas feasible
C="--preset car_train --symmetric --total-steps 2000000 --threads 1 --no-fov-terminate --blind --lambda-mode pid --kp 0.1 --ki 0.02 --e-max 0.04 --err-norm abs --e-ref 0.03 --psi-ref-deg 10 --w-dact 10"
python ppo_lagrangian.py $C --cost-limit 22.3 --cost-limit-e 98.7 --seed 1 --out runs/car_v2abs_feas_s1   # s1..s3
python analysis_car_feasible.py training --runs car_v2abs_feas
python analysis_car_feasible.py evalrl --runs car_v2abs_feas,car_v2abs,car_v2
```

**1. Sapuan Stanley di lintasan nyata (dengan noise, 5 seed; `stanley_sweep.png`).** RMS CTE turun monoton dengan k:

| k | 0.5 | 0.75 | 1.0 | 1.25 | 1.5 | 2.0 | 2.5 | **3.0** | (4.0) | (5.0) |
|---|---|---|---|---|---|---|---|---|---|---|
| RMS CTE, rata-rata v 0.11/0.20/0.30 [cm] | 5.51 | 4.75 | 4.20 | 3.81 | 3.50 | 3.04 | 2.68 | **2.44** | 2.11 | 1.92 |
| δ maks [°] | 14 | 15 | 15 | 16 | 17 | 21 | 24 | 25 (jenuh) | 25 | 25 |
| osc > 1 Hz [°] | 0.5 | 0.4 | 0.2 | 0.3 | 0.3 | 0.7 | 1.1 | 1.3 | 2.0 | 2.5 |

PPO-L (mean ± std 3 seed, `best.pt`): `car_v2` 3.07–3.35, `car_v2abs` 3.12–3.48 cm. **Stanley terbaik di rentang yang diminta adalah
k = 3.0, dan PPO-L TIDAK lebih baik.** Stanley menyamai PPO-L di k ≈ 1.7–2.0 dan mengalahkannya untuk k ≥ 2 di ketiga kecepatan.
PPO-L hanya lebih baik dari setelan mobil sekarang (k = 1). Di luar rentang (k 4–6) CTE sim masih turun, tetapi setir jenuh di 25°,
osilasi 2–3.5°, dan k = 6 mulai gagal di v = 0.3. Catatan: simulator meremehkan error (Stanley k = 1: sim 4.3 vs mobil 5.1 cm), dan
gain tinggi + delay yang tidak teridentifikasi lebih berisiko di mobil daripada di sim.

**2. Cost di path acak training (200 episode deterministik per kontroler; `costs_training_dist.json`).**

| Kontroler | J_C (frame tanpa lock + 20 bila gagal) | J_E (langkah \|ct\| ≥ 4 cm) | selesai |
|---|---|---|---|
| Stanley k = 3.0 | 26.7 | 0.0 | 0.49 |
| Stanley k = 1.0 | 19.7 | 155.7 | 0.76 |
| PPO-L car_v2abs s1 / s2 / s3 | 19.4 / 20.0 / 24.9 | 85.9 / 66.7 / 1.1 | 0.78 / 0.76 / 0.56 |

**Batas lama (d = 15, d_e = 50) tidak dicapai oleh satu pun kontroler**, sehingga infeasible. J_C dan J_E per episode juga dipengaruhi
kegagalan (episode gagal lebih pendek, jadi J_E kecil). Batas baru = pasangan yang dicapai bersama oleh kontroler dengan tingkat selesai
tertinggi (PPO-L s1) + 15 %: **d = 22.3, d_e = 98.7**.

**3. Training ulang `car_v2abs_feas` (3 seed; `training_car_v2abs_feas.png/json`, 25 % iterasi terakhir).**

| | s1 | s2 | s3 | rata-rata |
|---|---|---|---|---|
| J_C (d = 22.3) | 19.4 | 21.7 | 20.9 | **20.7 ✓** |
| J_E (d_e = 98.7) | 113.7 ✗ | 80.5 | 77.9 | **90.7 ✓** |
| iterasi yang memenuhi kedua batas | 35 % | 32 % | 41 % | 36 % |
| λ akhir (lama: ~55–78) | 0.00 | 0.74 | 0.88 | 0.54 |
| λ_e akhir (lama: 130–450) | 54.5 | 4.2 | 1.5 | 20.1 |

λ sekarang **terbatas dan tidak lagi naik linier**: λ berkisar 0–1 sepanjang training, λ_e sebagian besar 0–10. Rata-rata 3 seed memenuhi
kedua batas. Tetapi **s1 melanggar d_e di ~10 % akhir training** (J_E naik ke ~180, λ_e melonjak ke ~65), jadi λ_e belum
konvergen di seed itu. Per iterasi, batas hanya terpenuhi ~36 % karena tiap iterasi berisi sedikit episode yang variansnya besar.

**Lintasan nyata, rata-rata 3 seed, dengan noise** (`kak_table_feas.md`):

| Kontroler | RMS CTE v 0.11 / 0.20 / 0.30 [cm] | δ maks [°] | osc [°] | lulus KAK |
|---|---|---|---|---|
| Stanley k = 1.0 | 4.31 / 4.20 / 4.09 | 14–15 | 0.2 | 100 % |
| **Stanley k = 3.0** | **2.48 / 2.45 / 2.39** | 25 | 1.2–1.4 | 100 % |
| PPO-L car_v2abs [best.pt] | 3.48 / 3.24 / 3.12 | 19–20 | 0.8 | 100 % |
| PPO-L car_v2abs_feas [best.pt] | 3.08 / 2.89 / 2.78 | 21–22 | 0.7–2.7 | 87 % / 100 / 100 |
| PPO-L car_v2abs_feas [last.pt] | 3.83 / 3.70 / 3.69 | 15–16 | 0.2–0.5 | 100 % |

Batas feasible memperbaiki CTE PPO-L `best.pt` ~0.35 cm, tetapi `car_v2abs_feas_s2/best.pt` **berosilasi 3.5–5.7° di v = 0.11 dan
gagal kriteria osilasi KAK di 2 dari 5 seed noise**. `last.pt` jauh lebih halus (osc 0.2–0.5°, setara Stanley k = 1) tetapi CTE-nya lebih
besar. Tidak ada varian PPO-L yang mendekati Stanley k = 3 dalam RMS CTE.

**Kesimpulan untuk uji mobil:** pembanding Stanley yang adil adalah k ≈ 2–3, bukan k = 1. Langkah paling murah adalah menguji Stanley
dengan `--k 2` lalu `--k 3` di mobil (tanpa kode baru). PPO-L layak diuji sebagai perbandingan, bukan sebagai kontroler yang terbukti lebih baik.

### Deployment & MATLAB

- `deploy/` (lihat `deploy/README.md`): `rl_steer.py` (numpy), salinan identik `lane_obs.py`, `models/policy_car.npz`,
  `stanley_field.py` + `stanley_field_rl.patch` (`--controller rl`, default tetap Stanley, pengaman tidak berubah).
  `tests/test_deploy.py`: δ deploy vs simulator **max 3.7e-8 rad** (1502 langkah, termasuk 28 frame tanpa lock).
  Uji integrasi: patch diterapkan ke salinan kode Pi lalu `stanley_field.py --controller rl --dry-run` dijalankan pada video
  kamera mentah run 21 Nov. Program jalan sampai selesai (1011 frame armed, replay open-loop).
- MATLAB R2025b: `matlab/params_car.m`, `sim_car_stanley.m`, `test_car_equivalence.m` (data dari
  `python tools/export_car_mat.py`). Stanley versi mobil, tanpa noise, 736 langkah: selisih maks MATLAB vs Python
  x/y 5.6e-17 m, δ 4.2e-16 rad, CTE 1.4e-16 m, lock identik (`matlab/car_equivalence.txt`).

### Opsi B: skenario dengan batasan visibilitas aktif (`results/car/optionB/`, `optionB.py`)

Kenop mobil saja, semua default MATI. Flag ROI deteksi (`--roi-y-half/--roi-x-min/--roi-x-max`) dan delay buatan (`--extra-delay`)
ada di simulator dan di `deploy/pi_patch_rl_roi_delay.patch`. Dry-run dengan opsi default menghasilkan log identik byte demi byte
dengan kode Pi asli (`patch_check.md`). Lintasan: 36 stiker (periode 8.55 cm) + 4 tersembunyi (`track_check.md`).

```bash
python optionB.py sweep [--extra]                      # Stanley k 0.5–4 per skenario -> stanley_sweep*.json, scenarios*.md
python optionB.py costs --runs car_B                    # batas cost feasible dari pengendali acuan
python optionB.py select --runs car_B                   # pilih checkpoint di path acak validasi -> runs/car_B_s*/val_best.pt
python optionB.py evalrl --runs car_B [--extra]         # PPO-L di semua skenario -> scenarios_car_B[_extra].md + heatmap
python optionB.py evalrl --runs car_v2abs_feas --ckname best.pt [--extra]   # pembanding: policy lama
```

Hasil (detail dan protokol: `results/car/optionB/recommendation.md`):

- **Pada 54 skenario yang diminta, PPO-L tidak unggul di mana pun.** Stanley k* (≈ 4) lulus KAK 100 %, CTE 1.9–2.2 cm. PPO-L
  lulus 93–100 % tetapi CTE 0.5–1.3 cm lebih besar. Sebabnya, ROI yang diminta tidak mengikat: detektor hanya memakai 2 stiker
  terdekat, sehingga batasan visibilitas tidak aktif.
- Training ulang dengan DR ROI (car_B, car_B_ext, 3 seed) **tidak lebih baik** dari policy lama car_v2abs_feas.
- PPO-L hanya unggul saat ROI lateral sangat sempit. Pada |Y| ≤ 0.06 m, v 0.11–0.20, semua lulus, tetapi CTE PPO-L ~1 cm lebih
  kecil dari Stanley k* 1.25. Pada |Y| ≤ 0.04 m, v 0.11, tidak ada k Stanley yang lulus: k ≤ 1 CTE > 5 cm, k ≥ 1.25 kehilangan
  garis. PPO-L car_B_ext lulus 93 ± 9 %. Jika ROI terlalu jauh (X ≥ 0.35), semua pengendali gagal.
- Uji mobil yang direkomendasikan memakai 0.11 m/s (75 RPM yang sudah diukur) dengan `--roi-y-half 0.06` (A) dan `0.04` (B),
  Stanley vs `deploy/models/policy_car_B_ext_s3.npz`, bergantian, ≥ 3 run masing-masing. `test_deploy` untuk policy ini:
  6.7e-8 rad.

### Tugas akhir: PPO-L vs Stanley KAK (`results/car/final/`, `final.py`)

Lintasan nyata, tanpa ROI, v_real 0.11 m/s, dengan noise. Pembanding Stanley KAK k = 0.8 / 1.0 / 1.2. Training di preset
`car_final` (path acak berstiker R_min 0.5–1.5 m, panjang 2.5–4 m, v 0.09–0.15, noise ×0.7–1.5, delay 2 ± 1, gain ±10 %).

```bash
python final.py stanley && python final.py costs && python final.py select_refs
bash results/car/final/train_sweep.sh                         # 6 kombinasi bobot x 3 seed -> runs/car_final_c*_s*
python final.py select --runs car_final_c3 && python final.py evalrl --runs car_final_c3     # per varian
python final.py report --runs car_final_c3 --variants car_final_c1,...,car_final_c6
python final.py plot --ckpt runs/car_final_c3_s1/val_best.pt ; python final.py pareto       # pareto = diagnostik saja
```

Hasil (`final_summary.md`, `final_table.md`). Varian terbaik menurut validasi adalah c3 (w_dact 100, w_alpha 1), rata-rata 3 seed:

- **RMS CTE 2.92 cm vs 3.90 / 4.28 / 4.72** (lebih baik dari ketiga Stanley KAK).
- Lulus KAK 100 % untuk semua seed, dan lock setara.
- **RMS HE 14.1° vs 11.5–13.0°, max |α| 21° vs 13–16°**: lebih buruk.
- **Osilasi rata-rata 0.78°**, tetapi satu seed mencapai 1.23°.

Diagnostik Pareto (366 checkpoint) menunjukkan HE detektor ≈ α dan CTE–HE saling berlawanan. PPO-L mendominasi kurva Stanley
(~1° HE lebih kecil pada CTE sama), tetapi **tidak ada checkpoint yang sekaligus lebih baik dari k 1.2 di CTE dan dari k 0.8 di HE**.
Policy uji mobil: `deploy/models/policy_car_final_c3_s1.npz`. Perintahnya ada di `final_summary.md`.
Pemilihan ulang checkpoint dengan skor validasi berbobot HE (`python final.py reselect`, w = 1/2/3, tanpa training ulang)
tidak menghasilkan policy yang mendominasi Stanley k = 1.0: HE nyata 12.95–14.65° vs 12.31° (`reselect_he.md`).
Training ulang `car_he` (`final_he.py`, tikungan tajam diperbanyak, 6 kombinasi bobot heading × 3 seed) + aturan pemilihan
alternatif juga **tidak mendominasi Stanley k = 1.0 di set uji baru** (40 path, seed baru). Dua seed lebih baik di CTE dan HE,
tetapi lock-nya 0.01 poin persen lebih rendah, dan mean 3 seed gagal di HE. Detail: `results/car/final/final_summary.md` bagian 6,
`results/car/final_he/`.

### Catatan untuk mobil (belum dieksekusi; ubah di Pi)

1. **`actuator.rpm_min: 75`** memotong semua perintah kecepatan (v_cmd 0.12–0.30 m/s → 75 RPM), sehingga
   `speed_profile` tidak berlaku dan mobil selalu ~0.11 m/s. Turunkan `rpm_min` (firmware menganggap < 20 RPM = berhenti)
   bila profil kecepatan ingin dipakai. Policy PPO-L dilatih untuk 0.08–0.30 m/s; isi `--rl-v` dengan kecepatan nyata.
2. **`mps_per_rpm: 0.00647`** ~4.3× terlalu besar (encoder × 0.233 = kecepatan VO). Kalibrasi ulang dengan uji 1 meter
   (jalankan N detik, ukur jarak, bandingkan RPM rata-rata).
3. **`vehicle.wheelbase_m: 0.145` → 0.135** (diukur). Hanya memengaruhi odometri dan BLF.
4. **Pemetaan servo asimetris** (2.0 µs/° kiri, 6.0 µs/° kanan) belum diverifikasi. Hasil fit menyatakan sudut roda nyata
   = 0.55 δ (kiri) dan 1.66 δ (kanan), konsisten dengan servo linier ~3.6 µs/° simetris. Verifikasi dengan uji lingkaran
   setir penuh kiri dan kanan (R = L/tan δ), lalu samakan `servo_us_per_deg_left/right`. **Trim** (`servo_center_us`) juga
   harus dikalibrasi, karena policy simetris tidak bisa mengompensasi offset.
5. Kalibrasi BEV: tambah tag di X 0.6–0.85 m (skala BEV memampat ~15–20% di daerah jauh). Kalibrasi kamera dari
   pembimbing nyaris tidak monoton di pojok gambar.

### Keterbatasan

- **Satu run validasi, satu lintasan.** Geometri lintasan dari foto berperspektif. Delay dan g_R tidak teridentifikasi,
  dan pemetaan servo belum diverifikasi fisik.
- Simulator meremehkan error (Stanley 4.3 vs 5.1 cm, puncak 65–80%). Hasil PPO-L di mobil kemungkinan lebih buruk dari tabel.
- Batasan CMDP tidak terpenuhi rata-rata saat training (lihat di atas). Hasil di lintasan nyata baik, tetapi d / d_e perlu
  dikalibrasi ulang ke distribusi path training bila ingin training yang memenuhi batasan secara formal.
- Policy belum diuji di mobil. Uji pertama: `--dry-run`, lalu kecepatan rendah, dengan tangan siap di SPACE.

## Kesamaan dan perbedaan dengan kode MATLAB

Sama: state = titik depan/sensor `(x, y, θ)`, integrasi Euler, path pchip 3000 sampel,
definisi `crossTrack`, `psi_err = θ_ref − θ`, `α = asin(y_r/ρ)`, rate limit → saturasi steering,
hukum Stanley `δ = ψ_err + atan2(ke·ct, v)`, start `[0,0,0]`, berhenti 0.75 m dari goal.

Berbeda:
- `delta_max = 40°` (teks paper) bukan 90° (kode MATLAB). Ubah di `config.py` bila ingin persis.
- Gain Stanley 22.68 (PSO paper) berosilasi bang-bang pada δ_max 40°, jadi di-tuning ulang → `ke = 12`.
- Ditambah: delay aktuator, offset servo, noise sensor, kecepatan acak (domain randomization).
- Observasi RL ditambah `psi_la` = arah garis di look-ahead point relatif heading (terlihat kamera).

## Ke mobil mainan

1. Ukur L, δ_max, laju servo, FOV, ρ, frame rate, latensi, v → isi `toy_config()` di `config.py`.
2. `python ppo_lagrangian.py --preset toy --total-steps 2000000 --out runs/toy`
3. Di mobil: hitung observasi persis seperti `FovPathEnv._obs` (urutan & normalisasi sama!),
   lalu `δ = δ_max · clip(actor_mean(o), −1, 1)`. Jaringannya hanya MLP 2×64, cukup NumPy.
4. Periksa tanda: α, ψ_err, e_y positif = garis di KIRI mobil; δ positif = belok kiri.

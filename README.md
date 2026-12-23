# Safe Reinforcement Learning (PPO-Lagrangian) untuk Mobil Pengikut Garis dengan Batasan Area Pandang Kamera

Tugas Besar IK5127 Artificial Intelligence for Autonomous System.

| Nama | NIM |
|---|---|
| Marvin Gideon Purba | 13323062 |
| Muhammad Kamal Pasha | 13323078 |
| Fathir Arbi Fadillah | 13323085 |

**Ringkasan.** Proyek ini melatih kontroler setir mobil RC pengikut garis putus-putus. Kontroler dilatih dengan PPO-Lagrangian:
reward mengejar galat lintasan kecil dan setir halus, sedangkan cost membatasi jumlah frame saat garis hilang dari area pandang
kamera. Pelatihan dilakukan sepenuhnya di simulator Python yang dikalibrasi ke mobil nyata: dinamika, model kamera dan BEV,
detektor stiker, noise, dan latensi. Model terpilih, **PPO-L CAPS s5**, diekspor ke numpy dan dijalankan di Raspberry Pi. Di
lintasan nyata model ini mencapai RMS CTE 3.82 cm di simulasi dan 4.72 cm di mobil (uji lintasan R1).

## Struktur folder

| Folder / file | Isi |
|---|---|
| `ppo_lagrangian.py` | Algoritma PPO-Lagrangian (PID-Lagrangian, CAPS, policy simetris) dan pelatihan |
| `config.py` | Semua preset simulasi (`car`, `car_train`, `car_opt`, `car_n3`, ...): parameter kendaraan, reward, cost, domain randomization |
| `fov_env.py`, `car_env.py`, `car_model.py`, `lane_obs.py`, `path_utils.py`, `controllers.py` | Simulator: lingkungan Gymnasium, model mobil, kamera, detektor stiker, observasi, path acak, pengendali acuan Stanley dan pembungkus policy |
| `validate_car.py`, `noise_calib.py` | Identifikasi sistem dan kalibrasi noise terhadap log mobil nyata |
| `final.py`, `final_opt.py`, `final_opt2.py`, `final_he.py` | Pemilihan checkpoint (set validasi), evaluasi lintasan nyata (10 seed noise), set uji 40 lintasan |
| `final_sim_rl.py`, `final_sim.py`, `final_figs.py`, `final_fov.py` | Gambar dan animasi untuk laporan |
| `evaluate_car.py` | Metrik KAK, memakai fungsi yang sama dengan `analyze_run.py` di Pi |
| `tools/` | `export_policy_npz.py` (ekspor .npz untuk Pi), `static_gain.py`, `daftar_run.py`, `analisis_laporan/` (angka dan gambar Bab 5) |
| `deploy/` | Kode yang berjalan di Pi: `rl_steer.py`, `lane_obs.py`, model `.npz` (`models/`), patch `stanley_field.py`; `pi_patch/` = paket pasang siap pakai |
| `data_real/` | Data mobil nyata: kalibrasi kamera, BEV, waypoint lintasan, log uji (lihat "Dataset") |
| `runs/` | Checkpoint pelatihan. Yang di-commit hanya `car_opt2_t05s05_s5` (model laporan), `car_opt_a_s2` (ablasi CAPS), dan `car_n3_cs1_wd200_s1` (uji regresi). Run lain tercantum di `docs/daftar_run.md` beserta perintah pembuatannya |
| `results/` | Hasil evaluasi (JSON/MD) dan gambar. Gambar laporan ada di `results/car/final_sim_rl/` |
| `tests/` | Uji otomatis (ekuivalensi deploy dan simulator, regresi reward, detektor) |
| `docs/` | Proposal, catatan pengembangan (README lama), daftar run |
| `requirements.txt`, `requirements_pi.txt` | Dependensi laptop dan Raspberry Pi |

## Instalasi

Instalasi di laptop. Python yang dipakai 3.14.2 di Windows 11, dan cukup CPU, tidak perlu GPU.

```bash
git clone https://github.com/optimus-code11/fov_safe_RL_autocar.git
cd fov_safe_RL_autocar
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python tests/test_deploy.py --ckpt runs/car_opt2_t05s05_s5/val_best.pt   # cek instalasi: harus "[OK] ... < 1e-6"
```

Instalasi di Raspberry Pi: lihat `deploy/pi_patch/README.md` dan `requirements_pi.txt`. Pi hanya butuh numpy, tanpa torch.

Semua perintah di bawah dijalankan dari folder utama repo.

## Cara menjalankan

### (a) Pelatihan PPO-L CAPS s5 (preset `car_opt`)

Perintah sama dengan laporan Bab 4:

```bash
python ppo_lagrangian.py --preset car_opt --symmetric --total-steps 2000000 --threads 1 \
  --no-fov-terminate --blind --lambda-mode pid --kp 0.1 --ki 0.02 --err-norm abs \
  --e-ref 0.03 --psi-ref-deg 10 --w-dact 100 --w-alpha 1 --err-source det_clean \
  --cost-limit 13.9 --caps-t 0.5 --caps-s 0.5 --save-every 25 --seed 5 \
  --out runs/car_opt2_caps_s5
```

- **Kesamaan dengan model laporan.** Semua argumen sama persis dengan yang tersimpan di checkpoint model laporan
  `runs/car_opt2_t05s05_s5/val_best.pt`, kecuali `--out`. Model laporan dibuat dengan `results/car/opt2/train.sh`, varian
  `t05s05`, seed 5.
- **Lama pelatihan.** Sekitar 20 menit di CPU (1219 s di laptop kami) untuk 2 juta langkah, dengan 8 lingkungan
  paralel.
- **Folder keluaran.** `runs/car_opt2_caps_s5` berbeda dari folder model laporan, jadi checkpoint laporan tidak tertimpa.
  Isinya `best.pt`, `last.pt`, `ckpt_XXXX.pt` per 25 iterasi, `history.json`, dan `train.log`.
- **Hasil pelatihan ulang.** Bisa berbeda sedikit dari checkpoint asli, karena urutan operasi float dan versi PyTorch.

Checkpoint akhir `val_best.pt` dipilih di set validasi path acak (60 path, seed 98000+), berpasangan dengan
pengendali acuan Stanley k = 1. Lintasan nyata dan set uji tidak dipakai untuk memilih. Pemilihan untuk run hasil latih ulang:

```bash
python final_opt2.py select --runs car_opt2_caps       # semua runs/car_opt2_caps_s*/ -> val_best.pt + results/car/opt2/val_select_car_opt2_caps.json
```

`select` menulis `val_best.pt` ke folder run. Karena itu, jangan jalankan `select --runs car_opt2_t05s05`, karena
`val_best.pt` model laporan akan tertimpa.

Perintah (b) dan (c) di bawah memakai checkpoint asli `runs/car_opt2_t05s05_s5/val_best.pt`.

### (b) Evaluasi simulasi dan gambar laporan (`results/car/final_sim_rl/`)

```bash
python final_sim_rl.py figs          # gambar lintasan, sinyal, metrik 10 seed noise, ablasi CAPS (PNG 200 dpi + PDF) + angka_caps_s5.json
python final_sim_rl.py snapshot      # potret mobil + area pandang kamera di lintasan nyata
python final_sim_rl.py snapshot_uji  # sama, untuk satu lintasan set uji
python final_sim_rl.py anim          # animasi area pandang kamera (mp4, tidak di-commit)
python final_sim_rl.py episode_csv   # data per langkah episode seed 0 -> episode_caps_s5_seed0.csv (tidak menimpa)
python final_opt2.py evalreal --runs car_opt2_t05s05   # lintasan nyata, 10 seed noise -> results/car/opt2/rl_real_*.json
python final_opt2.py testset  --runs car_opt2_t05s05   # set uji 40 lintasan acak -> results/car/opt2/testset.json
```

Pengaturan simulasi lintasan nyata:
- preset `car_train`;
- 32 waypoint dari foto lintasan;
- kecepatan 0.11 m/s;
- noise detektor aktif, seed noise 0–9.

Penjelasan tiap gambar ada di `results/car/final_sim_rl/README.md`.

### (c) Ekspor model ke .npz

```bash
python tools/export_policy_npz.py --ckpt runs/car_opt2_t05s05_s5/val_best.pt --out deploy/models/policy_car_opt2_caps_s5.npz
python tests/test_deploy.py --ckpt runs/car_opt2_t05s05_s5/val_best.pt    # δ deploy (numpy) vs simulator (torch) < 1e-6
```

Hasil ekspor identik dengan `deploy/models/policy_car_opt2_caps_s5.npz` yang di-commit, yaitu model yang diuji di mobil. Ekspor
juga menyalin `lane_obs.py` ke `deploy/`, supaya observasi di Pi dibentuk oleh kode yang sama dengan simulator.

### (d) Menjalankan di Raspberry Pi

Pemasangan patch dan file dijelaskan di `deploy/pi_patch/README.md`. Setelah terpasang, jalankan di Pi:

```bash
python3 stanley_field.py --controller rl --rl-model models/policy_car_opt2_caps_s5.npz --dry-run      # motor mati, cek arah setir
python3 stanley_field.py --controller rl --rl-model models/policy_car_opt2_caps_s5.npz --rl-v 0.11 --headless --auto-start 5 --max-time 30
```

Log tersimpan di `runs/<waktu>_rl_k1.0_v0.3_<nama>/log.csv` di Pi, bersama `config_used.yaml`.

### (e) Analisis log mobil (`tools/analisis_laporan/`)

```bash
pip install pandas                                     # sudah termasuk di requirements.txt
python tools/analisis_laporan/analisis_mobil.py data_real/car_runs/20261207_125652_rl_k1.0_v0.3_R1_caps_s5/log.csv \
    --out tools/analisis_laporan/hasil/mobil_caps_s5_r1
python tools/analisis_laporan/gambar_sim_waktu.py results/car/final_sim_rl/episode_caps_s5_seed0.csv \
    --out tools/analisis_laporan/hasil/sim_waktu_caps_s5
```

Keluaran yang diharapkan untuk run CAPS s5 uji R1:
- durasi 26.6 s;
- RMS CTE 4.72 cm;
- CTE maks 15.3 cm;
- RMS HE 14.1°;
- lock 93.1 %;
- osilasi 0.29°;
- loop p95 35 ms.

Hasil yang sudah dijalankan ada di `tools/analisis_laporan/hasil/`.

## Konfigurasi simulasi

Semua preset didefinisikan di `config.py`, lalu dipilih dengan `--preset` dan didaftarkan di `PRESETS`.

Stanley (k = 1, setelan bawaan program Pi) hanya dipakai sebagai **pengendali acuan**, untuk:
- identifikasi sistem dan kalibrasi noise dari log mobil;
- menentukan batas cost d;
- referensi berpasangan saat memilih checkpoint di set validasi.

Stanley bukan pembanding hasil.

| Preset | Fungsi di `config.py` | Isi |
|---|---|---|
| `car` | `car_config` | Model mobil nyata hasil identifikasi: L 0.135 m, dt 1/30 s, v 0.11 m/s, δ maks 25°, laju setir 200°/s, ρ (look-ahead) 0.40 m, kamera dan BEV dari `bev.yaml` + `camera_calib.yaml`. Dipakai untuk pengendali acuan Stanley |
| `car_train` | `car_train_config` | `car` + observasi v3 (hanya keluaran detektor) + DR dasar + cost = frame tanpa lock. Dipakai untuk evaluasi PPO-L di lintasan nyata |
| `car_opt` | `car_opt_config` (`TRAIN_OPT`) | **Preset pelatihan model laporan.** Isinya `car_train` + distribusi path `TRAIN_FINAL` + 50 % path S-curve mirip lintasan nyata |
| `car_n3` | `car_n3_config` (`TRAIN_N3`) | `car_opt` + noise kondisi nyata uji mobil R1/R2: lock putus-sambung dan lompatan garis di tikungan (`NOISE_DEC`), DR noise ×0.5–1.5. Juga semantik Pi untuk garis hilang: lock hilang ≥ 8 frame → mobil berhenti, jalan lagi saat lock kembali, gagal bila diam > 3 s |

**Domain randomization `car_opt`** (dari `car_train_config` + `TRAIN_FINAL` + `TRAIN_OPT`), diacak per episode:
- **Path.** Path acak berstiker dengan R_min 0.5–1.5 m dan panjang 2.5–4 m. 50 % S-curve: lurus 0.2–0.5 m → R 0.8–1.2 m →
  R 0.5–0.8 m berlawanan → lurus 0.5–0.9 m. Periode stiker 8.55 cm.
- **Kecepatan.** 0.09–0.15 m/s.
- **Aktuator.** Delay 1–3 frame. Gain setir kiri/kanan ×0.9–1.1, independen.
- **Noise.** Noise detektor ×0.7–1.5 (noise per stiker hasil fit: arah 4°, spike 5 %). Jitter periode loop 1.8 ms.
- **Posisi awal.** |CTE awal| ≤ 4 cm, |HE awal| ≤ 10°.

**Reward per langkah** (`car_env.py`, `err_norm = abs`, galat dari detektor tanpa noise `err_source = det_clean`):

    r = −(ψ/10°)² − (α/30°)² − 2·(e/3 cm)² − 100·(a − a_prev)² + cos ψ

Arti simbol:
- e = CTE;
- ψ = HE;
- α = sudut titik look-ahead di ρ = 0.40 m;
- a = δ/25° (aksi ternormalisasi).

Penalti gagal 5. Gagal berarti lock hilang ≥ 8 frame sebelum ujung lintasan, atau |CTE| ≥ ρ.

**Cost.** c = 1 untuk setiap frame tanpa lock detektor (`fov_cost_mode = "lock"`). Batasnya **d = 13.9** frame per
episode, yaitu 0.95 × J_C Stanley k = 1 (14.63) di distribusi pelatihan `car_opt`, dihitung dengan `python final_opt.py costs`
→ `results/car/opt/costs_car_opt.json`. λ diatur dengan PID-Lagrangian: Kp 0.1, Ki 0.02.

**CAPS.** Regularisasi kehalusan aksi λ_T = 0.5 (temporal) dan λ_S = 0.5 (spasial, σ 0.05). Policy simetris kiri-kanan
(μ(Mo) = −μ(o)). Jaringannya MLP 2 × 64, tanh.

## Dataset (`data_real/`)

| Path | Isi |
|---|---|
| `data_real/data/real/calib/camera_calib.yaml` | Kalibrasi intrinsik kamera (K, koefisien distorsi D), IMX708 1280×720 |
| `data_real/data/real/calib/bev.yaml` | Homografi BEV (gambar → lantai, frame kendaraan) dan crop BEV, RMS 2.0 mm |
| `data_real/data/real/calib/bev_check.png` | Gambar cek BEV |
| `data_real/data/real/track_waypoints_m.csv` | 32 pusat stiker lintasan nyata [m] (x maju dari stiker pertama, y ke kiri), dari `track_photo.png` |
| `data_real/data/real/run_20261121_194506/` | Log Stanley k = 1 pertama (run identifikasi), dipakai untuk identifikasi sistem (`validate_car.py`) |
| `data_real/data/real/car_runs_20261209/` | Semua log uji R1 (cahaya baik) dan R2 (cahaya redup): Stanley, CAPS s5, opt_a s2. Dipakai untuk kalibrasi noise (`noise_calib.py`) |
| `data_real/car_runs/` | Log uji R1 yang dipakai laporan: CAPS s5 (`20261207_125652_...`) dan opt_a s2 (`20261207_125740_...`), masing-masing `log.csv` + `config_used.yaml` |
| `data_real/data/real/pi_code/` | Kode Pi asli (tidak diubah) |

Video run tidak disertakan.

Kolom `log.csv`, satu baris per frame kamera (sekitar 30 Hz), ditulis oleh `stanley_field.py`:

| Kolom | Arti |
|---|---|
| `t` | waktu sejak program mulai [s] |
| `dt` | periode loop frame ini [s] |
| `armed` | 1 = mobil aktif (sudah start). Analisis memakai baris `armed = 1` |
| `has_lock` | 1 = detektor mengunci garis pada frame ini |
| `n_dashes` | jumlah stiker terdeteksi |
| `cte_m` | CTE keluaran detektor [m], + = garis di kiri mobil |
| `he_rad` | HE keluaran detektor [rad] |
| `lat_rho_m` | offset lateral garis di jarak look-ahead ρ = 0.40 m [m] |
| `delta_cmd_rad` | perintah setir kontroler, sebelum pembatas laju [rad], + = kiri |
| `delta_sent_rad` | sudut setir yang dikirim ke servo, sesudah pembatas laju dan saturasi 25° [rad] |
| `v_cmd_mps` | kecepatan perintah [m/s], 0 saat berhenti |
| `out_a`, `out_b` | keluaran aktuator: pulsa servo [µs] dan perintah motor (RPM) |
| `yolo_stop` | 1 = berhenti karena deteksi YOLO (tidak dipakai di uji PPO-L) |
| `latency_ms` | latensi UDP (kosong bila tidak dipakai) |
| `odom_x`, `odom_y`, `odom_theta` | odometri model sepeda dari `v_cmd` dan `delta_sent` [m, m, rad], origin = posisi awal |
| `v_meas_mps` | kecepatan terukur encoder [m/s] |

## Angka laporan dan skrip yang menghasilkannya

| Angka / gambar di laporan | Nilai | Skrip (perintah) | File hasil |
|---|---|---|---|
| Kolom "Mobil nyata" Tabel 5.2: RMS CTE, CTE maks, RMS HE, lock, osilasi, loop p95 (run R1 CAPS s5) | 4.72 cm, 15.3 cm, 14.1°, 93.1 %, 0.29°, 35 ms | `tools/analisis_laporan/analisis_mobil.py` | `tools/analisis_laporan/hasil/mobil_caps_s5_r1.json` |
| Gambar 5.3 (respons mobil nyata vs waktu) | – | `tools/analisis_laporan/analisis_mobil.py` | `tools/analisis_laporan/hasil/mobil_caps_s5_r1.png/.pdf` |
| Tabel 5.4, CTE per bagian lintasan (mobil) | lurus awal 1.6, tikungan kiri 4.6, tikungan kanan 7.3, lurus akhir 4.2 cm | `tools/analisis_laporan/analisis_mobil.py` | `mobil_caps_s5_r1.json` (`segmen`) |
| Gambar 5.2 dan Tabel 5.4 kolom "Simulasi" | RMS CTE 3.82 cm (sebenarnya 2.14 cm) | `tools/analisis_laporan/gambar_sim_waktu.py` | `tools/analisis_laporan/hasil/sim_waktu_caps_s5.png/.pdf` |
| Episode simulasi seed 0, lintasan nyata | RMS CTE 3.82 cm, lock 98.8 % | `python final_sim_rl.py figs`, `episode_csv` | `results/car/final_sim_rl/angka_caps_s5.json`, `episode_caps_s5_seed0.csv` |
| Simulasi lintasan nyata, 10 seed noise | RMS CTE 4.02 ± 0.12 cm, lock 98.5 %, lulus 10/10 | `python final_sim_rl.py figs` (sama dengan `final_opt2.py evalreal`) | `results/car/final_sim_rl/angka_caps_s5.json`, `results/car/opt2/rl_real_car_opt2_t05s05.json` |
| Set uji 40 lintasan acak | RMS CTE 5.21 ± 1.18 cm, lulus 42.5 % | `python final_opt2.py testset` | `results/car/opt2/testset.json` |
| Ablasi CAPS: ayunan setir di bagian lurus | RMS δ 1.45° (CAPS) vs 5.59° (tanpa CAPS) | `python final_sim.py weave`, gambar: `python final_sim_rl.py figs` | `results/car/final_sim/ayunan_setir.json`, `results/car/final_sim_rl/fig_ablasi_caps.png` |
| Batas cost d | 13.9 (= 0.95 × 14.63) | `python final_opt.py costs` | `results/car/opt/costs_car_opt.json` |
| Identifikasi sistem (sim vs log Stanley) | – | `python validate_car.py --stage all` | `results/car/validation/fit.json` |
| Kalibrasi noise kondisi uji R1/R2 | – | `python noise_calib.py real/sim/compare` | `results/car/noise_dec/` |
| Gambar lintasan, sinyal, metrik, snapshot | – | `python final_sim_rl.py figs / snapshot / snapshot_uji` | `results/car/final_sim_rl/*.png/.pdf` |

## Uji otomatis

```bash
python tests/test_deploy.py --ckpt runs/car_opt2_t05s05_s5/val_best.pt   # deploy numpy == simulator (< 1e-6)
python tests/test_det_clean.py      # reward dari detektor bersih
python tests/test_car.py            # simulator == kode Pi (detektor, BEV, observasi)
python tests/test_optionB.py        # ROI/delay + regresi preset (baris RL lama dilewati bila run-nya tidak ada)
```

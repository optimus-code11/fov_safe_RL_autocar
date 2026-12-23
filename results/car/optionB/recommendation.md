# Opsi B: rekomendasi skenario uji mobil + protokol

Semua angka dari simulator preset `car` di lintasan nyata 36 stiker (`photo36@0.003`, 4 stiker tersembunyi di depan), dengan noise,
5 seed noise. PPO-L: mean ± std 3 seed training (`val_best.pt`, dipilih di path acak validasi, bukan di lintasan nyata).
Lulus = KAK (CTE RMS ≤ 5 cm, |δ| ≤ 30°, tidak ada osilasi > 5° pada > 1 Hz) **dan** lintasan selesai (garis tidak hilang 8 frame).

## 1. Ringkasan jujur

**Pada 54 skenario yang diminta (v {0.11, 0.20, 0.30} × ROI {penuh, |Y| ≤ 0.25/0.15/0.10, X ≤ 0.60/0.45} × delay {0,1,2}),
PPO-L tidak unggul di skenario mana pun.** Stanley terbaik (hampir selalu k = 4) lulus 100 % di semua 54 skenario dengan RMS CTE
1.9–2.2 cm. PPO-L juga lulus (93–100 %) tetapi RMS CTE-nya 0.5–1.3 cm lebih besar (car_B 2.8–3.1 cm, car_B_ext 3.0–3.2 cm,
policy lama car_v2abs_feas 2.7–3.1 cm). Tabel: `scenarios_car_B.md`, `scenarios_car_B_ext.md`, `scenarios_car_v2abs_feas.md`.

Kemungkinan penyebab:

1. **ROI yang diminta tidak mengikat.** Detektor (`LaneDetector._finish`) hanya memakai 2 stiker terdekat, yang hampir selalu
   berada di X ≈ 0.2–0.45 m dan |Y| < 0.10 m. ROI |Y| ≤ 0.10 atau X ≤ 0.45 hanya membuang stiker yang memang tidak dipakai, sehingga
   batasan visibilitas tidak aktif, dan dengan begitu keuntungan utama PPO-L (cost lock) tidak terpakai.
2. **Delay 1–2 frame kecil** dibanding dinamika di 0.11–0.30 m/s, sehingga Stanley gain tinggi tetap stabil.
3. **PPO-L lebih konservatif**: penalti perubahan aksi (`w_dact 10`), batas cost CTE `e_max 0.04`, dan training di path acak
   R ≥ 0.33 m (bukan lintasan ini). Stanley k = 4 secara khusus di-tuning per skenario di lintasan uji, PPO-L tidak.
4. **Training dengan DR ROI tidak menambah apa pun**: car_B / car_B_ext tidak lebih baik dari policy lama car_v2abs_feas (tanpa DR
   ROI) di skenario mana pun secara konsisten. Training juga tidak memenuhi batasan CMDP rata-rata (`training_car_B*.json`).

**PPO-L unggul hanya di skenario pelengkap dengan ROI lateral sangat sempit** (`scenarios_*_extra.md`):

| v [m/s] | ROI | delay | Stanley terbaik (k*) | PPO-L car_B | PPO-L car_B_ext | car_v2abs_feas (lama) |
|---|---|---|---|---|---|---|
| 0.11 | \|Y\| ≤ 0.06 | 0 | k 1.25: lulus 100 %, CTE 4.07 cm | 100 %, 3.04 ± 0.24 | 100 %, 3.16 ± 0.15 | 100 %, 2.99 ± 0.18 |
| 0.20 | \|Y\| ≤ 0.06 | 0 | k 1.25: 100 %, 3.91 | 100 %, 2.89 ± 0.14 | 100 %, 2.98 ± 0.14 | 100 %, 2.81 ± 0.15 |
| 0.11 | \|Y\| ≤ 0.04 | 0 | **semua k gagal**: k ≤ 1 selesai tapi CTE 5.5–6.3 cm; k ≥ 1.25 kehilangan garis | 67 ± 47 % | **93 ± 9 %**, 3.15 ± 0.11 | 67 ± 47 % |
| 0.20 | \|Y\| ≤ 0.04 | 0 | semua k gagal | 33 % | 47 % | 53 % |
| 0.11 | X ≥ 0.35 | 0–4 | semua gagal (garis hilang) | 0 % | 0 % | 0 % |

Mekanismenya adalah trade-off yang hanya muncul saat ROI mengikat: Stanley gain tinggi mengoreksi dengan agresif, stiker terdekat keluar dari
ROI sempit, lock hilang 8 frame, mobil berhenti. Gain rendah menjaga lock tetapi CTE melewati 5 cm. PPO-L (dilatih dengan cost lock,
observasi δ sebelumnya dan α) berada di antara keduanya. Keunggulan ini juga ada pada policy lama tanpa DR ROI, jadi asalnya dari
training dengan cost lock, bukan dari DR ROI.

## 2. Rekomendasi skenario uji mobil

Kedua skenario memakai **kecepatan yang sudah diukur (75 RPM ≈ 0.11 m/s, `rpm_min` tetap)**. Tidak ada ekstrapolasi RPM–kecepatan
yang diperlukan, dan tidak ada perubahan `config.yaml`. Hanya flag patch `pi_patch_rl_roi_delay.patch`.

| | Skenario A (utama) | Skenario B (stres) |
|---|---|---|
| Flag | `--roi-y-half 0.06` | `--roi-y-half 0.04` |
| Stanley | `--k 1.25` (k* sim) | `--k 1.0` (k terbesar yang masih selesai di sim) |
| PPO-L | `policy_car_B_ext_s3.npz` | sama |
| Prediksi sim Stanley | selesai, CTE 4.07 cm (3.9–4.2 per seed noise) | selesai, **gagal KAK**: CTE 5.45 cm (5.2–5.7) |
| Prediksi sim PPO-L (seed yang dipasang) | selesai, CTE 3.33 cm (3.30–3.37) | selesai, CTE 3.23 cm (3.15–3.34) |
| Yang diukur | selisih RMS CTE (~0.7–1 cm) | Stanley gagal KAK / berhenti vs PPO-L lulus |

Keamanan: kecepatan sama dengan semua run sebelumnya. Bila garis hilang 8 frame mobil berhenti (`lane.lost_frames_stop`), sehingga
kegagalan di skenario B = mobil berhenti di tengah lintasan, bukan keluar jalur dengan kecepatan tinggi. SPACE / `q` / Ctrl+C tetap aktif.

**Catatan seed (harus disebut di laporan):** `car_B_ext_s3` dipilih untuk dipasang karena paling konsisten di skenario A/B pada semua
delay (100 % lulus di |Y| ≤ 0.06 dan ≤ 0.04, delay 0/2/4). Pemilihan seed ini memakai hasil skenario uji, jadi angka "seed yang dipasang"
optimistis. Angka yang adil untuk PPO-L adalah mean 3 seed di tabel bagian 1. Seed lain bisa gagal di skenario B (car_B_ext_s1 80 %,
car_B_s2 0 %).

**Risiko yang membuat hasil mobil bisa berbeda:**

- Simulator meremehkan CTE (validasi: Stanley sim 4.43 vs mobil 5.10 cm, ~15 %). Skenario A Stanley 4.07 cm × 1.15 ≈ 4.7 cm, dekat batas KAK.
- ROI |Y| ≤ 0.04 m sangat sempit. Bias lateral kalibrasi BEV atau trim servo (`servo_center_us`) beberapa cm bisa membuat **kedua**
  pengendali kehilangan garis. Policy simetris tidak bisa mengompensasi trim, jadi trim harus dikalibrasi dulu (`test_actuators.py`).
- Pemetaan servo asimetris (g_L 0.55, g_R 1.66) belum diverifikasi fisik.

## 3. Protokol

### Persiapan (laptop, folder `fov_safe_rl`)

```bash
python tests/test_deploy.py --ckpt runs/car_B_ext_s3/val_best.pt      # wajib [OK] (< 1e-6); sudah diuji: 6.7e-8 rad
scp deploy/pi_patch_rl_roi_delay.patch deploy/rl_steer.py deploy/lane_obs.py pi@<ip>:~/stanley_field/
scp deploy/models/policy_car_B_ext_s3.npz pi@<ip>:~/stanley_field/models/
```

### Di Pi (folder `~/stanley_field`), sekali

```bash
cp stanley_field.py stanley_field.py.bak && cp lane_detector.py lane_detector.py.bak
patch -p1 --dry-run < pi_patch_rl_roi_delay.patch && patch -p1 < pi_patch_rl_roi_delay.patch
# cek: mobil diam di titik start, lock harus terlihat di layar untuk kedua ROI
python3 stanley_field.py --dry-run --roi-y-half 0.06
python3 stanley_field.py --dry-run --roi-y-half 0.04 --controller rl --rl-model models/policy_car_B_ext_s3.npz --rl-v 0.11
```

Bila di titik start lock tidak stabil dengan `--roi-y-half 0.04` (mobil diletakkan lurus di atas garis), skenario B dibatalkan: bias
lateral nyata lebih besar dari margin ROI dan hasilnya tidak bisa dibandingkan dengan simulator.

### Urutan run (bergantian, ≥ 3 per pengendali per skenario)

Start selalu dari pose yang sama dengan run identifikasi (titik awal lintasan, mobil lurus searah garis, baterai sama). Catat di kertas
untuk setiap run: selesai (melewati stiker terakhir) / berhenti di stiker ke-berapa.

```bash
# Skenario A: S1 P1 S2 P2 S3 P3
python3 stanley_field.py --controller stanley --k 1.25 --roi-y-half 0.06 --headless --auto-start 5 --max-time 40 --tag A_S1
python3 stanley_field.py --controller rl --rl-model models/policy_car_B_ext_s3.npz --rl-v 0.11 --roi-y-half 0.06 --headless --auto-start 5 --max-time 40 --tag A_P1
python3 stanley_field.py --controller stanley --k 1.25 --roi-y-half 0.06 --headless --auto-start 5 --max-time 40 --tag A_S2
python3 stanley_field.py --controller rl --rl-model models/policy_car_B_ext_s3.npz --rl-v 0.11 --roi-y-half 0.06 --headless --auto-start 5 --max-time 40 --tag A_P2
python3 stanley_field.py --controller stanley --k 1.25 --roi-y-half 0.06 --headless --auto-start 5 --max-time 40 --tag A_S3
python3 stanley_field.py --controller rl --rl-model models/policy_car_B_ext_s3.npz --rl-v 0.11 --roi-y-half 0.06 --headless --auto-start 5 --max-time 40 --tag A_P3

# Skenario B: sama, ganti --roi-y-half 0.04 dan Stanley --k 1.0, tag B_S1 ... B_P3
python3 stanley_field.py --controller stanley --k 1.0 --roi-y-half 0.04 --headless --auto-start 5 --max-time 40 --tag B_S1
python3 stanley_field.py --controller rl --rl-model models/policy_car_B_ext_s3.npz --rl-v 0.11 --roi-y-half 0.04 --headless --auto-start 5 --max-time 40 --tag B_P1
# ... B_S2 B_P2 B_S3 B_P3
```

`--auto-start 5` memberi 5 s untuk menjauh setelah Enter, `--max-time 40` cukup untuk ~3.1 m pada 0.11 m/s (~28 s).
Satu run yang dibatalkan operator (SPACE karena bahaya) dicatat sebagai gagal, tidak diulang diam-diam.

### Analisis

```bash
python3 analyze_run.py runs/*_A_S* runs/*_A_P* && cp runs/summary.csv runs/summary_A.csv
python3 analyze_run.py runs/*_B_S* runs/*_B_P* && cp runs/summary.csv runs/summary_B.csv
```

`analyze_run.py` menimpa `runs/summary.csv` setiap dipanggil, jadi salin langsung. Laporkan per run: RMS CTE, CTE maks, lock %,
osilasi > 1 Hz, KAK lulus, selesai. Laporkan juga mean ± std per pengendali.

### Kriteria keputusan (ditetapkan sebelum uji)

- **Skenario A:** PPO-L dinyatakan unggul bila semua run PPO-L selesai dan lulus KAK, dan **RMS CTE terbesar PPO-L < RMS CTE terkecil
  Stanley** (rentang 3 run tidak tumpang tindih). Bila tumpang tindih: tambah sampai 5 run per pengendali. Bila masih tumpang tindih,
  hasilnya **tidak konklusif**, bukan kemenangan.
- **Skenario B:** PPO-L unggul bila jumlah run yang lulus KAK + selesai lebih banyak (mis. PPO-L 3/3 vs Stanley 0/3).
- Hasil apa pun (termasuk Stanley unggul atau keduanya gagal) dilaporkan apa adanya, bersama perbandingan prediksi sim di tabel
  bagian 2.

## 4. Uji yang sudah dilakukan untuk rekomendasi ini

- `tests/test_deploy.py --ckpt runs/car_B_ext_s3/val_best.pt`: 1547 langkah (31 tanpa lock), max |δ deploy − δ sim| = 6.7e-8 rad.
- Dry-run kode Pi + patch (`tests/pi_dryrun_harness.py`) pada video run identifikasi, 1051 frame, tanpa error untuk
  `--controller rl --rl-model models/policy_car_B_ext_s3.npz --roi-y-half 0.06`, idem `0.04`, dan `--k 1.25 --roi-y-half 0.06`.
  Stiker terdeteksi rata-rata 3.69 (|Y| ≤ 0.06) dan 3.27 (|Y| ≤ 0.04) per frame (replay open-loop, hanya uji jalan).

# Kalibrasi noise & baseline Stanley terhadap uji mobil 7/9 Des 2026 (langkah 1–3, sebelum training ulang)

Data: `data_real/data/real/car_runs_20261209/` (TEMUAN.md). Log mobil hanya dipakai untuk kalibrasi simulator.
Tabel lengkap: [noise_compare.md](noise_compare.md). Skrip: `noise_calib.py` (real / sim / compare / stanley_check / costs),
`tools/static_gain.py`. Belum ada training.

## 1. Noise deteksi dan domain randomization

### Model sebelumnya

| Bagian | Nilai | Lokasi |
|---|---|---|
| Noise per stiker per frame | posisi 0, arah σ 4°, spike 5 %/stiker (posisi σ 1 cm, arah σ 20°) | `config.CarConfig` (`noise_pos`, `noise_dir_deg`, `spike_*`), diterapkan di `car_env.CarEnv._detect` |
| Detektor | `LaneFinish` = `_finish` Pi (p1/p2 terdekat, konsistensi 35°, lompatan CTE > 10 cm = lock hilang) | `lane_obs.py` |
| DR `car_opt` | noise ×0.7–1.5, delay 1–3, gain ±10 %, v 0.09–0.15 m/s, jitter dt 1.8 ms, 50 % S-curve | `config.TRAIN_FINAL` / `TRAIN_OPT` |
| Tidak ada | lock putus-sambung yang bergantung tikungan, lompatan garis yang ikut mengubah CTE | – |

### Perbandingan dengan log (Stanley k = 1, lintasan nyata, 0.11 m/s)

| | sd dHE [°/frame] | sd dCTE [cm/frame] | lock % | putus/s | burst 1 / 2–3 / ≥4 | lompatan >10°/s | p99 \|dHE\| [°] | berhenti (lost ≥ 8) |
|---|---|---|---|---|---|---|---|---|
| Mobil 9 Des (4 run, cahaya redup) | 2.5–3.2 (2.97) | 1.0–1.34 (1.21) | 83–91 | 0.8–2.0 | 0.57 / 0.21 / 0.22 | 0.8–1.3 | 15–18 | 3 dari 4 run |
| Mobil 7 Des (1 run, cahaya baik) | 1.29 | 0.54 | 99 | 0.34 | 1.00 / 0 / 0 | 0.45 | 10 | 0 |
| Sim lama `car` (100 seed) | 3.32 | 1.35 | 98 | 0.19 | 0.70 / 0 / 0.30 | 1.01 | 15 | 0 % episode |
| **Sim baru `car_n2` (100 seed)** | **3.54** | **1.42** | **87** | **1.76** | **0.54 / 0.24 / 0.21** | **1.26** | **19** | **50 % episode** |

Temuan:
- **Noise putih per frame di simulator lama TIDAK lebih kecil dari mobil.** Nilainya sudah sedikit lebih besar dari 9 Des
  (3.32 vs 2.97° dan 1.35 vs 1.21 cm), dan jauh lebih besar dari 7 Des. Angka σ ≈ 2° / 0.8 cm di TEMUAN adalah
  sd(beda)/√2. Noise σ 4° di sim berlaku per stiker, bukan per keluaran detektor. Nilai ini tidak diubah.
- Yang memang kurang di simulator adalah **lock putus-sambung**: 0.19 vs 1.6 kali/s, lock 98 vs 88 %. Di mobil, putusnya
  lock **bergantung tikungan**. Peluang per frame 2.5 % untuk \|HE\| < 10° dan 15–19 % untuk \|HE\| ≥ 15°. Lock putus
  terjadi saat \|HE\| median 21° dan \|CTE\| 6 cm.
- **Lompatan HE di tikungan** juga kurang. Di mobil 5–10 %/frame untuk \|HE\| ≥ 10°, di sim lama datar ~3 %. Lompatan
  di mobil adalah **rotasi garis di sekitar stiker terdekat**: dCTE/dHE = −0.39 cm/° dengan korelasi −0.98, sesuai X₁ ≈ 0.22 m.
  Median 15°, p90 23°. 40 % kembali dalam 1 frame.

Perubahan. Kenop baru di `CarConfig`, semuanya default 0 = mati, dan preset lama tetap identik:
`sim_car_lama` sama byte demi byte sebelum/sesudah, dan `tests/test_car.py`, `test_det_clean.py`, `test_optionB.py`,
`test_deploy.py` lolos.
- Bobot tikungan w dihitung dari sudut **geometris** stiker terlihat terdekat terhadap mobil, naik linier dari 10° ke 15°.
- `drop_p0/p1` (0.018 / 0.18): peluang burst dimulai = p0 + (p1 − p0)·w. Panjang burst diambil dari pmf log 9 Des, 1–7
  frame. Selama burst detektor tidak melihat stiker, sama seperti HSV gagal di Pi.
- `jump_p0/p1` (0 / 0.05): semua stiker terukur diputar ±U(12°, 25°) di sekitar p1 selama 1–3 frame. Perubahan CTE muncul
  dengan sendirinya lewat `LaneFinish`.
- Kedua peluang ikut dikali pengali DR noise. Detektor bersih (`det_clean`, sinyal reward) tidak terpengaruh.
- Preset **`car_n2`** = `car_opt` + nilai di atas + DR noise **×0.5–1.5** (sebelumnya 0.7–1.5). Noise ×0.5 masih lebih bising
  dari 7 Des (sd dHE 2.5 vs 1.3°), jadi batas bawah tidak dibuat lebih tinggi dari 0.5.

Catatan / keterbatasan:
- **Semantik "lock hilang ≥ 8 frame" berbeda.** Di Pi, mobil berhenti lalu jalan lagi saat lock kembali (`go = lost < 8`).
  Di simulator, episode gagal. Dengan `car_n2`, 50 % episode Stanley gagal di lintasan nyata. Di mobil, 3 dari 4 run Stanley
  9 Des mengalami ≥ 1 kali berhenti. Jadi angkanya sebanding, tetapi distribusi training jadi didominasi kegagalan
  (lihat keputusan terbuka A).
- RMS HE sim tetap lebih kecil dari mobil (7.9 vs 10.3°). Ini masalah amplitudo puncak tikungan yang sudah diketahui
  (65–80 %), bukan noise.
- `lane_detector.py` v5 di Pi punya `close_m` dan aturan \|CTE\| > 0.20 m = lock hilang, tetapi file itu tidak ada di repo
  sehingga tidak dimodelkan. Aturan 0.20 m baru aktif jauh di luar pita KAK.
- Statistik seluruh-run untuk beberapa run RL tidak andal: bagian bergerak hanya 1–3 s karena encoder/diangkat.
  Kalibrasi hanya memakai run Stanley.

## 2. Baseline Stanley sim vs Pi

**Simulator sudah memakai v_ref = speed_profile, sama seperti Pi**, sehingga tidak ada kode yang perlu diubah. `PiStanley`
(`car_env.py`) meng-import `speed_profile` + `stanley_steer` dari `pi_code/controllers.py`, dengan `CarConfig.pi_controller`
= v_max 0.3, v_min 0.12, slow_cte_gain 4, slow_he_gain 1 (sama dengan `config_used.yaml` 7/9 Des). Semua evaluasi preset
mobil (`final*.py`, `optionB.py`, `audit_servo.py`, `evaluate_car.py`) memakai `PiStanley`.

Bukti (`stanley_check.json`):
- Rumus `PiStanley` pada (cte, he) log Stanley nyata dibandingkan `delta_cmd` Pi: selisih maksimum **0.015°** di 7 run
  (pembulatan log). Rumus dengan v = 0.11 meleset sampai 8°. v_ref median 0.23–0.28 m/s.
- Regresi per frame Stanley sim, dd/dCTE 1.77 °/cm dan dd/dHE 0.95, cocok dengan mobil 9 Des (0.96–1.75 dan 0.56–0.87).
- TEMUAN poin 5 berasal dari `tools/metrik_semua_run.py`, yang membuat Stanley pembanding sendiri dengan `stanley(cte, he, 0.11)`.
  Simulator tidak memakai rumus itu.

J_C Stanley k = 1 (300 episode distribusi training, seed 70000+, `costs_*.json`):

| preset | J_C | gagal | batas d_L = 0.95 × J_C |
|---|---|---|---|
| `car_opt` (cek reproduksi) | 14.63 ± 5.37 | 2 % | **13.9** (identik dengan `results/car/opt/costs_car_opt.json`) |
| `car_n2` | 85.7 ± 42.2 | 50 % | **81.4** |

Di `car_n2`, J_C didominasi frame tanpa lock di tikungan. Karena peluang putus bergantung pada sudut stiker terdekat
terhadap mobil, policy hanya bisa berada di bawah batas dengan HE yang lebih kecil di tikungan. Ini memang perilaku yang
diinginkan.

## 3. Uji gain statis (`tools/static_gain.py`, `static_gain*.json`)

Observasi tetap: garis lurus sejajar, he 0, v_obs 0.11, lock ada. 30 langkah dengan umpan balik `delta_sent`/`a_prev`
persis rantai Pi (`rl.act` → RateLimiter 200°/s → saturasi 25° → `rl.commit`). Ini juga yang terjadi selama hitungan
mundur auto-start (TEMUAN temuan 1). Pembanding: Stanley-Pi −3.84° (−2.5 cm) dan ±3.03° (±2 cm), sekitar 1.5 °/cm.

| policy | cte | δ langkah 1 | δ langkah 5 | δ langkah 10 | δ langkah 30 | rasio vs Stanley | target (≤ 2×, konvergen) |
|---|---|---|---|---|---|---|---|
| caps_s5 | −2.5 cm | −4.8° | −7.3° | −7.3° | **−7.3°** | 1.91 | lulus (tipis) |
| caps_s5 | ±2.0 cm | ∓3.9° | ∓5.9° | ∓5.9° | ∓5.9° | 1.95 | lulus (tipis) |
| opt_a_s2 | −2.5 cm | −3.3° | −14.2° | −20.0° | **−21.3°** | 5.55 | **gagal** (merayap ±18° dalam 0.3 s) |
| opt_a_s2 | ±2.0 cm | ∓2.6° | ∓11.7° | ∓17.6° | ∓19.7° | 6.49 | **gagal** |
| c3_s1 / policy_car / B_ext_s3 (lama) | −2.5 cm | −6.7° | | | −12.6 / −12.9 / −24.0° | 3.3–6.3 | gagal |

Cocok dengan TEMUAN (opt_a −3 → −21°, caps −6 … −12°). Gain efektif caps ≈ 2.9 °/cm dan opt_a ≈ 8.5 °/cm.
Umpan balik `delta_sent`/`a_prev` adalah sumber "rayapan": aksi pertama opt_a kecil (−3.3°), tetapi naik ×6.5 dalam
1 s pada input yang sama. caps_s5 hanya lulus tipis di uji statis. Kegelisahannya di mobil berasal dari noise yang
diteruskan dengan gain ~2× Stanley.

## Keputusan terbuka sebelum training ulang skala besar

A. **Semantik lock hilang ≥ 8 frame di `car_n2`.** Pilihan:
   (1) biarkan gagal = konservatif, tetapi 50 % episode Stanley gagal;
   (2) tiru Pi: mobil berhenti lalu jalan lagi, gagal hanya bila lock tidak kembali dalam T detik. Ini perlu mematikan
   reward progres saat diam;
   (3) potong ekor pmf burst (≤ 3 frame).
   Rekomendasi: (2), karena paling sesuai mobil.
B. **Gerbang gain statis** dalam pemilihan checkpoint: `tools/static_gain.py` (≤ 2× Stanley-Pi, konvergen) sebagai syarat,
   sebelum skor validasi.
C. Perbaikan deploy TEMUAN poin 1 (`rl.reset()` tiap frame selama belum armed) belum diterapkan ke patch Pi.

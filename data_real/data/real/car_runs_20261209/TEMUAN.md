# Uji mobil nyata R1 (cahaya baik) dan R2 (cahaya redup): data dan temuan

Isi folder:
- `logs/<run>/log.csv` dan `config_used.yaml`: log per frame dari Pi (`~/stanley_field_v5/runs/`). Video tidak disertakan karena ukurannya.
- `tools/`: skrip analisis. Jalankan dari dalam `logs/`, misalnya `cd logs && python ../tools/metrik_jendela_0_9s.py`.
- `metrik_semua_run.txt`, `metrik_jendela_0_9s.txt`: hasil skrip tersebut.
- `perbandingan_R2.png`: CTE, HE, δ, dan spektrum δ untuk Stanley, CAPS s5, dan opt_a s2 pada 0–9.5 s pertama.

## Setelan yang dipakai di Pi

- Kode: `~/stanley_field_v5` (dari supervisor; simulator dibangun dari versi ini) ditambah patch `deploy/stanley_field_rl.patch`, `rl_steer.py`, dan `lane_obs.py`.
- Model: `policy_car_opt2_caps_s5.npz` dan `policy_car_opt_a_s2.npz`, dengan `--rl-v 0.11`.
- `lane_detector.py` v5 setara dengan `LaneFinish`, dengan dua tambahan: kernel closing `close_m`, dan aturan |CTE| > `max_cte_m` (0.20 m) dianggap lock hilang.
- Stanley di Pi: `stanley_steer(cte, he, v_ref, k=1, k_soft=0.1, heading_gain=1)` dengan **v_ref = speed_profile(...) ≈ 0.25–0.28 m/s** (v_max 0.3), padahal kecepatan nyata ≈ 0.11 m/s karena rpm_min 75.
- Mode headless dengan `--auto-start 3`.

## Kualitas data

- Run R2: lock putus-sambung di tengah lintasan untuk semua controller, termasuk Stanley (lock 60–67%), karena cahaya redup dan gambar kabur. Beberapa run RL diangkat tangan di tengah (v_meas melonjak ke 1–3 m/s).
- Karena itu perbandingan yang adil hanya pada 0.5–9 s pertama (lurus dan belokan pertama), untuk run dengan lock ≥ 90% di rentang itu.

| Controller | n run | RMS CTE | RMS HE | laju setir | dδ/dCTE per frame |
|---|---|---|---|---|---|
| Stanley k=1 | 4 (R2) | 2.3–3.0 cm | 9–11° | 5–10 °/s | 1.0–1.8 °/cm |
| CAPS s5 | 5 | 2.6–3.4 cm | 8.5–10.5° | 7–15 °/s | 1.5–2.4 °/cm |
| opt_a s2 | 2 | 3.1–3.5 cm | 3–10° | 12–22 °/s | osilasi ±20° @ ~0.4 Hz |

## Temuan

1. **Bug deploy: state RL merayap sebelum mobil jalan.** Selama hitungan mundur auto-start, mobil diam dan policy terus dihitung, dengan `delta_sent`/`a_prev` diumpan balik. Contoh: CTE −2.5 cm dan HE 0 menghasilkan opt_a_s2 −3° → −21° dalam 0.4 s, dan caps_s5 −6 sampai −12°. Stanley tetap −1°. `rl.reset()` hanya dipanggil saat tombol `g`. Perbaikan di Pi: panggil `rl.reset()` setiap frame selama `not armed`.
2. **Noise deteksi nyata lebih besar dari asumsi.** Di lintasan lurus, sd(ΔHE) 2.5–3.4° dan sd(ΔCTE) 1.0–1.3 cm per frame, setara noise putih σ ≈ 2° dan 0.8 cm. Run R1 (cahaya lebih baik): sd(ΔHE) ≈ 1.3°, sd(ΔCTE) ≈ 0.5 cm. Di tikungan tajam HE melompat 15–25° antar frame. Perubahan δ dijelaskan oleh perubahan input dengan R² ≈ 0.9, jadi "gelisah" berasal dari noise deteksi yang diteruskan, dan CAPS memperkuatnya sekitar 1.3× dibanding Stanley.
3. **Gain statis policy tinggi**, sekitar 3–5 °/cm (CAPS) dan sekitar 8 °/cm (opt_a), dibanding Stanley di Pi sekitar 1.5 °/cm (karena v_ref ≈ 0.28).
4. **opt_a_s2 berosilasi sendiri** ±20° pada sekitar 0.4 Hz walaupun CTE/HE kecil. Pada R1, 48% energi δ berada di atas 1 Hz.
5. **Baseline Stanley di simulator tidak sama dengan Stanley di Pi** (simulator memakai v = 0.11, Pi memakai v_ref ≈ 0.28), sehingga Stanley di simulator lebih agresif.

## Koreksi (setelah analisis ulang; isi di atas tidak diubah)

Detail dan angka: `results/car/noise_dec/noise_report.md` dan `noise_compare.md` (skrip `noise_calib.py`).

- **Temuan 5 salah.** Stanley di simulator (`car_env.PiStanley`) sudah memakai v_ref = `speed_profile` dari
  `pi_code/controllers.py`, dengan setelan yang sama dengan `config_used.yaml` (v_max 0.3, v_min 0.12, slow_cte_gain 4,
  slow_he_gain 1). Rumus itu, diterapkan pada (cte, he) log Stanley nyata, sama dengan `delta_cmd` Pi (selisih maksimum
  0.015°, akibat pembulatan log). Angka "v = 0.11" berasal dari `tools/metrik_semua_run.py`, yang membuat Stanley pembanding
  sendiri dengan `stanley(cte, he, 0.11)`. Simulator tidak memakai rumus itu.
- **Angka σ di temuan 2 salah sebagai pembanding simulator.** sd(ΔHE) dan sd(ΔCTE) per frame di simulator lama sudah sama atau
  sedikit lebih besar dari log R2 (3.3° vs 2.5–3.2°, dan 1.35 vs 1.0–1.34 cm). Noise acak per frame di simulator sudah cukup.
  Yang memang kurang di simulator adalah lock putus-sambung (0.19 vs 0.8–2.0 kali/s) dan lompatan HE (rotasi garis di sekitar
  stiker terdekat), keduanya di tikungan. Keduanya sekarang dimodelkan di preset `car_n2` / `car_n3`.
- Catatan temuan 1: `rl.reset()` tiap frame selama belum armed (patch deploy dengan reset) mengurangi rayapan, tetapi tidak
  menghilangkannya, karena `delta_sent` dari RateLimiter tetap diumpan balik. Lihat `results/car/opt3/summary.md`.

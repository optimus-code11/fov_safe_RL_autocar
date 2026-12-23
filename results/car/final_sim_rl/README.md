# Visualisasi simulasi untuk laporan: PPO-L saja (`final_sim_rl.py`)

Model utama: **PPO-L CAPS s5**, yaitu model yang diuji di mobil: `deploy/models/policy_car_opt2_caps_s5.npz`. Simulasi memakai
checkpoint sumbernya, `runs/car_opt2_t05s05_s5/val_best.pt` (tercatat di metadata `source` npz; selisih δ npz vs simulator
< 1e-6 rad, `tests/test_deploy.py`). Model **opt_a_s2** (`runs/car_opt_a_s2/val_best.pt`, sumber `policy_car_opt_a_s2.npz`) hanya
dipakai di gambar ablasi CAPS. Tidak ada Stanley sebagai pembanding.

Setup sama dengan `final_sim.py` / `final.real_episode`: lintasan nyata 36 stiker (simulasi, preset car/car_train), 0.11 m/s,
dengan noise, seed noise 0–9. Simulator dan model tidak diubah. Folder `results/car/final_sim/` tidak ditimpa.

```bash
python final_sim_rl.py figs     # gambar 1-4 + angka_caps_s5.json
python final_sim_rl.py anim     # anim_fov_caps_s5.mp4
```

## File

| File | Isi |
|---|---|
| `fig_lintasan_caps_s5.png/.pdf` | Peta lintasan nyata (garis stiker) dengan jejak mobil CAPS s5 (seed 0) diwarnai \|CTE detektor\|, tanda start, dan label segmen lurus / tikungan kiri / tikungan kanan (tikungan = \|κ\| ≥ 1 m⁻¹) |
| `fig_sinyal_caps_s5.png/.pdf` | Terhadap posisi s (seed 0): CTE detektor (pita target ±5 cm), HE detektor, δ terkirim (batas ±25°), status lock |
| `fig_metrik_caps_s5.png/.pdf` | Batang mean ± std 10 seed noise (titik = tiap seed) untuk RMS CTE, lock %, osilasi > 1 Hz, δ maks, dengan garis target 5 cm / 90 % / 5° / 30° |
| `fig_ablasi_caps.png/.pdf` | δ terhadap s untuk CAPS s5 dan opt_a_s2 (tanpa CAPS) pada seed noise 0 yang sama; panel bawah = δ dikurangi tren 0.15 m, hanya di bagian lurus (\|κ\| < 0.3 m⁻¹) |
| `anim_fov_caps_s5.mp4` (tidak di-commit) | Animasi CAPS s5: peta zoom mengikuti mobil dengan area pandang kamera, stiker terlihat, p1/p2, garis fit, titik look-ahead dan sinar α, kedip merah + "LOCK HILANG" saat lock hilang; panel pandangan kamera (frame kendaraan); panel kecil CTE dan δ yang berjalan. 30 fps (real time), 1600 × 900, H.264 (`avc1`), 760 frame, 25.3 s. Buat ulang dengan `python final_sim_rl.py anim` |
| `anim_fov_caps_s5.json` | Parameter video (frame, fps, resolusi, codec) |
| `fig_snapshot_caps_s5.png/.pdf` | Snapshot gaya paper acuan, lintasan nyata (seed 0): jejak + 7 potret mobil dengan area pandang kamera dan stiker terlihat (lihat bagian "Snapshot") |
| `fig_snapshot_caps_s5_uji.png/.pdf` | Sama untuk satu lintasan set uji (#23, RMS CTE mendekati median) |
| `fig_snapshot_caps_s5*.json` | Posisi tiap potret (s, t, lock, CTE detektor) dan metrik episode |
| `anim_peta_caps_s5.mp4` (tidak di-commit) + `anim_peta_caps_s5_t8s.png` | Animasi demo sederhana: hanya peta 1920 × 1080 (`python final_sim_rl.py anim_peta`), pratinjau t = 8 s |
| `angka_caps_s5.json` | Semua angka di balik gambar: episode seed 0, 10 seed noise per seed, ablasi, set uji 40 lintasan |
| `episode_caps_s5_seed0.csv` | Data per langkah episode `fig_sinyal_caps_s5` (lihat bagian "Data per frame") |

PNG 200 dpi; PDF vektor. Ukuran huruf 12–14 pt untuk cetak setengah halaman A4.

## Angka di balik gambar 3: lintasan nyata (simulasi), 0.11 m/s, 10 seed noise

| Metrik | mean ± std | min – maks | Target | Tercapai |
|---|---|---|---|---|
| RMS CTE [cm] | **4.02 ± 0.12** | 3.82 – 4.25 | ≤ 5 | ya (10/10 seed) |
| lock [%] | **98.51 ± 0.21** | 98.1 – 98.8 | ≥ 90 | ya |
| osilasi setir > 1 Hz [°] | **0.17 ± 0.03** | 0.12 – 0.22 | ≤ 5 | ya |
| δ maks [°] | **14.71 ± 1.74** | 12.7 – 18.4 | ≤ 30 | ya |

Lulus KAK (CTE, δ, osilasi) dan selesai: **10/10 seed**. Angkanya identik dengan evaluasi tersimpan
(`results/car/opt2/rl_real_car_opt2_t05s05.json`); cek ada di `angka_caps_s5.json["cek_vs_evaluasi_tersimpan"]`.
Episode seed 0 (gambar 1, 2, animasi): RMS CTE 3.82 cm, RMS HE 11.76°, lock 98.8 %, δ maks 13.4°, osilasi 0.12°.

## Ablasi CAPS (gambar 4), 10 seed noise (`results/car/final_sim/ayunan_setir.json`)

| | RMS δ di bagian lurus [°] | total variasi δ [°/m] |
|---|---|---|
| CAPS s5 (dengan CAPS) | **1.45 ± 0.08** | 65.3 ± 8.8 |
| opt_a_s2 (tanpa CAPS) | 5.59 ± 1.01 | 147.3 ± 16.8 |

Ayunan opt_a_s2 lambat: frekuensi dominan 0.57 Hz di bagian lurus terakhir (seed 0). Karena itu ayunan ini tidak tertangkap
metrik osilasi > 1 Hz (KAK), tetapi terlihat jelas di gambar 4.

## Set uji 40 lintasan acak (seed baru, R_min nyata 0.57–0.90 m, 0.11 m/s, dengan noise; `results/car/opt2/testset.json`)

CAPS s5, mean ± std atas 40 lintasan:

| Metrik | Nilai |
|---|---|
| RMS CTE [cm] | 5.21 ± 1.18 |
| CTE maks [cm] | 14.28 ± 2.53 |
| RMS HE [°] | 17.22 ± 3.73 |
| maks \|α\| [°] | 20.12 ± 4.96 |
| lock [%] | 98.67 ± 0.23 |
| osilasi > 1 Hz [°] | 0.15 ± 0.04 (maks 0.27) |
| δ maks [°] | 17.88 ± 4.45 |
| lulus KAK | **42.5 % (17/40)** |

Lintasan set uji lebih tajam dari lintasan nyata (R_min nyata 0.50 m di satu tikungan, sedangkan set uji punya tikungan
0.57–0.90 m yang lebih panjang dan lebih banyak). **Semua 23 kegagalan KAK di set uji disebabkan RMS CTE > 5 cm.** Tidak ada
yang karena δ > 30°, osilasi > 5°, atau tidak selesai.

## Snapshot (`python final_sim_rl.py snapshot`, `snapshot_uji`)

Isi gambar:
- garis stiker (kuning) dan jejak titik poros depan PPO-L CAPS s5 (biru);
- potret mobil dengan ukuran asli dan arahnya;
- area pandang kamera (poligon area terlihat dari model kamera bev.yaml + K, D, crop BEV 0–0.9 m × ±0.4 m, diisi transparan);
- stiker yang terlihat pada potret itu (bingkai hijau);
- waypoint lintasan dari `data_real/data/real/track_waypoints_m.csv` (lingkaran kecil; hanya lintasan nyata).

Area pandang kamera (0.9 m) lebih panjang dari jarak antar potret, jadi potret dibagi ke dua panel bersumbu sama:
(a) potret ganjil, (b) potret genap. Nomor potret berurutan sepanjang lintasan. Legenda juga memuat "Stiker terlihat"
untuk menjelaskan bingkai hijau. Judul tidak ada di dalam gambar (ditulis di caption).

**`fig_snapshot_caps_s5`**: lintasan nyata (simulasi), 0.11 m/s, seed noise 0 (episode sama dengan gambar 1–2).
**RMS CTE 3.82 cm**, RMS HE 11.76°, lock 98.8 %, lulus KAK. Panel bertumpuk (lintasan lebar).

| No | Posisi | s [m] | t [s] | CTE detektor [cm] |
|---|---|---|---|---|
| 1 | start | 0.70 | 0.00 | +1.9 |
| 2 | lurus | 1.07 | 5.76 | −1.2 |
| 3 | masuk tikungan kiri | 1.44 | 9.60 | −5.8 |
| 4 | keluar tikungan kiri | 1.74 | 12.42 | −2.7 |
| 5 | masuk tikungan kanan | 2.08 | 15.22 | +6.0 |
| 6 | di dalam tikungan kanan | 2.27 | 16.75 | +7.6 |
| 7 | dekat ujung | 3.04 | 24.35 | +0.8 |

Lock ada di ketujuh potret. CTE di potret 3, 5, 6 melewati ±5 cm sesaat (masuk tikungan). RMS CTE seluruh episode tetap 3.82 cm.

**`fig_snapshot_caps_s5_uji`**: set uji 40 lintasan, lintasan **#23** (R_min nyata 0.64 m, seed noise 700023). Lintasan ini
dipilih karena RMS CTE CAPS s5-nya (5.36 cm) paling dekat dengan median 40 lintasan (5.35 cm). Lintasan ini tidak pernah dipakai
untuk training maupun pemilihan model. **RMS CTE 5.36 cm** (sama dengan evaluasi tersimpan), RMS HE 15.01°, lock 99.0 %, selesai,
tetapi **tidak lulus KAK** karena RMS CTE > 5 cm. Ini jujur mencerminkan median set uji: hanya 42.5 % lintasan uji yang lulus.
Potret disebar merata sepanjang s. Panel berdampingan karena lintasannya tinggi. Tidak ada waypoint (lintasan acak).

| No | Posisi | s [m] | t [s] | CTE detektor [cm] |
|---|---|---|---|---|
| 1 | start | 0.00 | 0.00 | −0.1 |
| 2 | tikungan kiri | 0.58 | 7.78 | −0.7 |
| 3 | tikungan kanan | 1.16 | 12.48 | +10.8 |
| 4 | lurus (keluar tikungan) | 1.73 | 17.56 | +8.2 |
| 5 | lurus | 2.31 | 22.39 | +2.6 |
| 6 | lurus | 2.89 | 27.34 | +0.5 |
| 7 | dekat ujung | 3.46 | 32.43 | +2.8 |

Garis tetap terlihat sepanjang lintasan (lock 99 %). Error besar terjadi di tikungan kanan yang tajam (potret 3–4), lalu
kembali ke < 3 cm di bagian lurus.

## Data per frame: `episode_caps_s5_seed0.csv` (`python final_sim_rl.py episode_csv`)

Ini episode yang sama dengan `fig_sinyal_caps_s5` dan `fig_lintasan_caps_s5`:
- lintasan nyata (simulasi), seed noise 0, 0.11 m/s;
- model `runs/car_opt2_t05s05_s5/val_best.pt`;
- `F.real_episode`, sama dengan `final_figs._ep_job`.

Isinya 760 baris, satu baris per langkah simulasi. Selisihnya dengan log yang dipakai untuk gambar < 5e-6, hanya karena
pembulatan ke 6 angka penting.

| Kolom | Isi |
|---|---|
| `t` | waktu sejak episode mulai [s] |
| `s` | posisi di sepanjang lintasan [m] (mulai 0.70) |
| `x`, `y`, `theta` | pose mobil di dunia [m, m, rad] |
| `has_lock` | 1/0, lock detektor (aturan sama dengan Pi) |
| `n_dashes` | jumlah stiker terdeteksi |
| `cte_m` | CTE keluaran detektor, dengan noise; ini yang dilihat policy [m] |
| `he_rad` | HE keluaran detektor [rad] |
| `cte_true_m` | CTE geometris tanpa noise atau bias: offset titik lintasan terdekat dalam frame mobil, + = lintasan di kiri mobil [m] |
| `delta_sent_rad` | sudut setir terkirim [rad] |
| `kappa` | kelengkungan lintasan di `s` [1/m], + = belok kiri. Konvensinya sama dengan label segmen di gambar: \|κ\| ≥ 1 tikungan, \|κ\| < 0.3 lurus |
| `stopped` | 1 jika mobil sedang berhenti (logika tahan/berhenti) |

**Hal yang perlu diperhatikan saat memakai CSV ini:**
- **Langkah waktu tidak tepat 1/30 s.** Preset `car_train` memakai jitter periode loop seperti Pi (std 1.8 ms), sehingga
  langkah waktu berkisar 28.2–38.3 ms dengan rata-rata 33.36 ms. Pakai kolom `t` apa adanya, jangan `indeks/30`.
- **Baris tanpa lock.** Ada 9 baris dengan `has_lock = 0`, dan di baris itu `cte_m` dan `he_rad` bernilai 0. Saring
  `has_lock = 1` sebelum menghitung statistik CTE/HE.
- **Kolom `stopped` selalu 0 di episode ini.** Episode lintasan nyata memakai `lost_mode = "fail"`, karena logika
  tahan/berhenti (`"resume"`) hanya ada di preset car_n3/car_n4. Kolom ini tetap disertakan agar format CSV sama untuk
  episode lain.
- **Posisi baris tanpa lock.** Lock hilang di baris 517 (1 frame, tikungan kanan) dan di baris 752–759 (8 frame, ujung
  lintasan, s 3.13–3.16 m, saat stiker sudah habis). Episode berakhir sebagai "selesai" di baris 759.

**Cek angka.** RMS CTE detektor episode ini dihitung dari CSV atas baris `has_lock = 1`:

    sqrt(mean(cte_m[has_lock == 1]^2)) = 3.8165 cm  ->  3.82 cm

Angka ini sama dengan judul gambar 1/2 dan `angka_caps_s5.json`, yaitu `evaluate_car.kak` → analyze_run. Angka
pembanding di episode yang sama:
- RMS `cte_true_m` = 2.14 cm;
- lock 98.8 %;
- episode selesai dan lulus KAK.

## Model opt4 (gambar `*_opt4.png`): belum dibuat

Training Opt4 belum selesai. 8 dari 12 run selesai (485 iterasi), tetapi 4 run `car_n4_cs2_wd100_s3` dan
`car_n4_cs2_wd200_s{1,2,3}` terhenti di iterasi 310–325 (22 Des, 22:17). Seleksi dan ekspor belum dijalankan, jadi belum ada
model opt4 terpilih. Setelah diekspor (`results/car/opt4/export.json`), gambar 1–3 dibuat dengan
`python final_sim_rl.py figs --model opt4`.

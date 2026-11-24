# Simulasi kontroler akhir (lintasan nyata, sim preset car, 0.11 m/s, dengan noise)

Kontroler yang diuji = protokol uji mobil (`results/car/final/final_summary.md` bagian 9):
- Stanley k = 1.0
- PPO-L CAPS s5 (`runs/car_opt2_t05s05_s5/val_best.pt`, `deploy/models/policy_car_opt2_caps_s5.npz`)
- PPO-L opt_a_s2 (`runs/car_opt_a_s2/val_best.pt`, `deploy/models/policy_car_opt_a_s2.npz`)

Episode = `final.real_episode`, setup yang sama dengan tabel evaluasi. Perintah: `python final_sim.py figs | anim | fov | weave | all`.

| File | Isi |
|---|---|
| `anim_real_3kontroler_aligned_s.mp4` | Animasi 3 kontroler sekaligus, disejajarkan posisi s (bukan waktu), seed noise 0: lintasan + mobil, zoom skala asli, CTE detektor vs s, error lateral geometris vs s, kotak teks waktu/CTE/δ per mobil |
| `anim_real_fov_caps_s5_vs_stanley.mp4` | CAPS s5 vs Stanley + area pandang kamera: stiker terlihat, p1/p2, look-ahead α, margin FOV, lock |
| `anim_real_fov_opt_a_s2_vs_stanley.mp4` | opt_a_s2 vs Stanley, tampilan yang sama |
| `fig_sinyal_vs_s.png` | CTE detektor, HE detektor, error geometris, dan δ terkirim vs s (seed 0) |
| `fig_metrik_10seed.png` | RMS CTE, RMS HE, lock, osilasi > 1 Hz, δ maks, maks \|α\| (mean ± std 10 seed noise) |
| `metrik.json`, `ayunan_setir.json` | Angka di balik gambar |

Video `.mp4` tidak ikut di-commit (`.gitignore`). Buat ulang dengan `python final_sim.py anim` dan `python final_sim.py fov`
(±5 menit; codec avc1 tidak tersedia, jadi dipakai mp4v).

## Ringkasan

Mean 10 seed noise, semuanya lulus KAK 100 %:

| | RMS CTE [cm] | RMS HE [°] | lock [%] | osc > 1 Hz [°] | δ maks [°] | RMS δ di bagian lurus [°] | total variasi δ [°/m] |
|---|---|---|---|---|---|---|---|
| Stanley k = 1.0 | 4.28 | 12.31 | 98.42 | 0.17 | 12.8 | 1.58 | 98 |
| PPO-L CAPS s5 | 4.02 | 12.27 | 98.51 | 0.17 | 14.7 | 1.45 | 65 |
| PPO-L opt_a_s2 | 3.49 | 12.17 | 98.44 | 0.74 | 15.9 | **5.59** | 147 |

(5 seed CAPS: RMS δ lurus 1.45–1.68°, TV 65–72 °/m; c3_s1: 2.35°, 222 °/m.)

**Temuan dari simulasi visual: opt_a_s2 "berayun" di bagian lurus.** δ berosilasi sekitar ±10° dengan periode ~0.3 m (~3 s,
~0.35 Hz) di s 0.7–1.3 m dan 2.6–3.1 m (`fig_sinyal_vs_s.png`, panel bawah). Ayunan ini konsisten di 10 seed noise (RMS δ lurus
5.6 ± 1.0°, Stanley 1.6°). Metrik osilasi KAK (> 1 Hz) **tidak menangkapnya** (0.74°), karena frekuensinya di bawah 1 Hz.
Mobil tetap di garis (error geometris ≤ 1 cm di bagian lurus), tetapi setir terus bekerja. CAPS s5 sehalus Stanley, dengan total
variasi δ lebih kecil (65 vs 98 °/m).

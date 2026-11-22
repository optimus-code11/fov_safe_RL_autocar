# Simulasi MATLAB: Stanley vs PPO-Lagrangian (batasan FOV)

Simulasi, plot, dan video di MATLAB. Policy RL **dilatih di Python** (`ppo_lagrangian.py`) lalu bobotnya
diekspor ke `.mat`. Hasil simulasi MATLAB identik dengan Python (selisih < 1e-7 m, sudah diuji).

## Cara pakai
1. (Python) latih policy dengan parameter mobilmu (`toy_config()` di `config.py`):
   `python ppo_lagrangian.py --preset toy --symmetric --total-steps 1500000 --out runs/toy`
2. (Python) ekspor: `python export_policy_mat.py --ckpt runs/toy/best.pt --out matlab/policy_toy.mat`
3. (MATLAB) buka folder `matlab/`, jalankan `main_compare.m`.
   Atur `PRESET`, `MAKE_VIDEO`, `FOLLOW_CAM` di bagian atas skrip.

Hasil: `results_toy/comparison.png|svg`, `snapshots`, `phase`, `animation.mp4`, `results.mat`.

## File
| File | Isi |
|---|---|
| `params_toy.m` | **Parameter mobil RC** (L = 13,5 cm terukur; sisanya tebakan → ganti) |
| `params_paper.m` | Parameter skala paper (validasi terhadap skrip paper) |
| `main_compare.m` | Skrip utama: simulasi, metrik, plot, video |
| `sim_episode.m` | Loop simulasi: observasi → kontroler → delay → rate limit → saturasi → kinematika |
| `measure_errors.m` | CTE, ψ_err, α, ψ_la, h (konvensi sama dengan skrip paper) |
| `make_obs.m` | Observasi policy (urutan & normalisasi sama dengan Python) + noise sensor |
| `policy_act.m` | Forward MLP 7-64-64-1 (tanh), versi simetris |
| `find_point_at_distance.m`, `build_path.m` | Port dari skrip paper |
| `animate_compare.m` | Video MP4 (VideoWriter) |
| `compute_metrics.m`, `draw_vehicle.m`, `draw_fov.m`, `save_fig.m` | Helper |

## Mode buta (evaluasi adil)
`P.blind_when_out_of_fov = true` di `params_*.m`: saat |α| ≥ ᾱ, `make_obs.m` menahan ψ, α, ct, dan psi_la di
nilai valid terakhir, untuk policy RL maupun Stanley. Sama dengan `blind_when_out_of_fov` di Python
(hasil identik sudah diuji). Default `false` = perilaku lama.

## Penting
- **Parameter di `params_toy.m` harus sama dengan saat training.** `main_compare.m` memberi warning bila
  L, dt, v, δ_max, ρ, ᾱ, atau delay berbeda dari yang tersimpan di file policy. Setiap kali mengganti
  parameter mobil: ubah `config.py` → latih ulang → ekspor → ubah `params_toy.m`.
- Mengubah `P.v` di MATLAB (dalam `v_range` saat training) boleh tanpa latih ulang. Begitu juga noise dan lintasan.
- Lintasan sendiri: isi `P.waypoints` (meter). Tikungan tertajam sebaiknya ≥ R belok min dan ≥ R kritis FOV
  (dicetak saat `params_toy` dipanggil).
- `P.ke` (gain Stanley) skala mobil RC: hasil `python tune_stanley.py --preset toy`.

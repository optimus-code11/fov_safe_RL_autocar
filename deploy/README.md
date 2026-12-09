# Deploy PPO-Lagrangian ke Raspberry Pi (`--controller rl`)

Isi folder ini (kode Pi asli di `data/real/pi_code/` **tidak diubah**):

| File | Isi |
|---|---|
| `rl_steer.py` | `RLSteer`: forward MLP numpy (tanpa torch), observasi dari `lane_obs.py`, keluaran δ [rad] |
| `lane_obs.py` | Salinan **identik** `../lane_obs.py` (pembentuk observasi yang sama dengan simulator). Disalin ulang otomatis oleh `tools/export_policy_npz.py` |
| `models/policy_car.npz` | Bobot policy (dari `tools/export_policy_npz.py`) |
| `stanley_field.py` | `stanley_field.py` Pi + opsi `--controller rl` (default tetap Stanley) |
| `stanley_field_rl.patch` | Patch yang sama untuk diterapkan ke `stanley_field.py` di Pi |

## Pasang di Pi

```bash
# di laptop (folder fov_safe_rl): ekspor policy terpilih
python tools/export_policy_npz.py --ckpt runs/<run terpilih>/best.pt --out deploy/models/policy_car.npz
python tests/test_deploy.py --ckpt runs/<run terpilih>/best.pt      # wajib lolos: |δ deploy − δ sim| < 1e-6
scp deploy/rl_steer.py deploy/lane_obs.py pi@<ip>:~/stanley_field/
scp deploy/models/policy_car.npz pi@<ip>:~/stanley_field/models/
# di Pi (folder stanley_field): terapkan patch ATAU pakai deploy/stanley_field.py sebagai file terpisah
cd ~/stanley_field && patch -p1 --dry-run < stanley_field_rl.patch && patch -p1 < stanley_field_rl.patch
```

Tidak perlu torch di Pi. Yang dibutuhkan hanya numpy (sudah ada).

**Pembaruan 9 Des 2026: `rl.reset()` selama belum armed.** `stanley_field_rl.patch` dan `pi_patch_rl_roi_delay.patch` sekarang
memanggil `rl.reset()` setiap frame selama `not armed`, misalnya selama hitungan mundur `--auto-start`, tepat sebelum
`lost = 0 if res.has_lock else lost + 1`. Kedua patch diuji `patch --dry-run` pada `stanley_field_v5` / `pi_code` yang bersih.
Kalau Pi **sudah** dipasangi patch lama, patch baru akan ditolak ("Reversed (or previously applied) patch"). Pakai patch tambahan:

```bash
cd ~/stanley_field_v5 && cp stanley_field.py stanley_field.py.bak2
patch -p1 --dry-run < stanley_field_rl_reset.patch && patch -p1 < stanley_field_rl_reset.patch
```

Blok itu berisi `rl.reset()`, `last_delta_sent = 0.0`, dan `steer_rl.reset(0.0)`. Selama belum armed, servo tidak menerima
perintah, jadi state umpan balik PPO-L dinolkan. Blok ini hanya aktif bila `--controller rl`, dan jalur Stanley terbukti identik
byte demi byte di dry-run. Uji: `python tools/static_gain.py --unarmed --steps 90` (tidak boleh merayap).

## Menjalankan

```bash
python3 stanley_field.py --controller rl --dry-run                 # cek arah setir di layar dulu (motor mati)
python3 stanley_field.py --controller rl --rl-v 0.11               # jalan: tekan g, SPACE berhenti, q keluar
python3 stanley_field.py --controller rl --rl-model models/policy_car.npz --rl-v 0.11 --headless --auto-start 5 --max-time 30
```

- `--rl-v`: kecepatan **nyata** [m/s] untuk observasi v. Selama `rpm_min: 75` semua perintah terpotong ke 75 RPM
  (~0.11 m/s), jadi pakai 0.11. Kalau kecepatan nyata diubah, isi nilai hasil ukur. Policy dilatih untuk 0.08–0.30 m/s.
- Pengaman tidak berubah: mobil berhenti bila garis hilang 8 frame (`lane.lost_frames_stop`), SPACE, `q`, dan Ctrl+C.
  Saat lock hilang, setir ditahan di state RateLimiter seperti Stanley. Policy tidak dipanggil saat lock hilang.
- `vehicle.max_steer_deg` harus 25 (sama dengan training). `RLSteer` menolak dijalankan bila berbeda.

## Alur per frame (identik dengan simulator `car_env.CarEnv`)

1. `res = lane.detect(...)` (kode Pi), lalu `lost` diperbarui.
2. Bila `res.has_lock`: `delta_cmd = rl.act(res, last_delta_sent)`. Observasi v3:
   `[he/(π/4), α/30°, cte/0.10, δ_terkirim_sebelumnya/25°, a_prev, v/0.20]`,
   dengan α = asin(clip(lookahead_lat/ρ)), ρ = 0.40 m.
   Bila lock hilang: `delta_cmd = steer_rl.y` (tahan).
3. `delta_rl = steer_rl(delta_cmd, dt)`, lalu `car.command(...)` (saturasi 25° di `steer_to_us`).
4. `rl.commit(delta_cmd)` (a_prev frame berikutnya), `last_delta_sent = delta_sent`.

Tanda: δ + = belok kiri, cte + = garis di kiri mobil, sama dengan `stanley_steer`. Policy simetris kiri-kanan
(μ(Mo) = −μ(o)), sehingga **tidak bisa mengompensasi trim servo**. `servo_center_us` harus dikalibrasi dulu
(roda lurus pada δ = 0) dengan `test_actuators.py`.

## Uji

`python tests/test_deploy.py --ckpt <ckpt>` menjalankan episode simulator (lintasan nyata, dengan noise, v 0.11/0.20/0.30).
Untuk urutan pengukuran yang sama, uji ini memeriksa bahwa observasi dan δ dari `RLSteer` (numpy) identik dengan
simulator/torch (< 1e-6), termasuk logika "tahan saat lock hilang" + `commit`.

## Opsi B: ROI deteksi & delay buatan (default MATI)

`pi_patch_rl_roi_delay.patch` = patch gabungan untuk `stanley_field.py` (`--controller rl` + delay buatan + flag ROI) dan
`lane_detector.py` (ROI). Patch ini **menggantikan** `stanley_field_rl.patch` (keduanya dibuat terhadap file Pi asli; terapkan
salah satu saja).

```bash
cd ~/stanley_field && cp stanley_field.py stanley_field.py.bak && cp lane_detector.py lane_detector.py.bak
patch -p1 --dry-run < pi_patch_rl_roi_delay.patch && patch -p1 < pi_patch_rl_roi_delay.patch
python3 stanley_field.py --roi-y-half 0.15 --dry-run            # ROI |Y| <= 0.15 m
python3 stanley_field.py --roi-x-max 0.45 --extra-delay 1        # ROI X <= 0.45 m + delay buatan 1 frame
```

| Kenop | Flag | Config | Arti |
|---|---|---|---|
| ROI lateral | `--roi-y-half M` | `lane.roi_y_half_m` | stiker yang pusatnya \|Y\| > M (frame kendaraan) diabaikan sebelum `_finish()` |
| ROI jarak | `--roi-x-min M`, `--roi-x-max M` | `lane.roi_x_min_m`, `lane.roi_x_max_m` | stiker dengan X di luar [min, max] diabaikan |
| Delay buatan | `--extra-delay N` | `controller.extra_delay_frames` | sudut setelah RateLimiter dikirim ke servo N frame kemudian |

`bev.yaml` dan ukuran BEV tidak berubah. Dengan delay buatan, observasi PPO-L tetap memakai sudut SEBELUM delay (sama dengan
simulator). Log `delta_sent_rad` berisi sudut yang benar-benar dikirim (sesudah delay).

Policy tugas akhir (tanpa ROI, 0.11 m/s): `models/policy_car_final_c3_s1.npz` (`runs/car_final_c3_s1/val_best.pt`, `test_deploy`
6.8e-8 rad). Perintah uji ada di `results/car/final/final_summary.md`.

Policy untuk uji Opsi B: `models/policy_car_B_ext_s3.npz` (dari `runs/car_B_ext_s3/val_best.pt`, `test_deploy` 6.7e-8 rad).
`models/policy_car.npz` lama tidak diubah. Skenario, perintah persis, dan kriteria keputusan: `results/car/optionB/recommendation.md`.

Uji (`results/car/optionB/patch_check.md`): dry-run deterministik (`tests/pi_dryrun_harness.py`, jam palsu 1/30 s/frame) pada
video asli 21 Nov memberi `log.csv` **identik byte demi byte** antara kode Pi asli dan patch dengan opsi default (Stanley),
serta antara patch lama dan patch baru (`--controller rl`).

# Patch PPO-L untuk `stanley_field.py` di Raspberry Pi

Patch ini menambahkan opsi `--controller rl` ke program Pi `stanley_field.py`. Tanpa opsi itu, perilaku Stanley tidak
berubah. Kode Pi asli ada di `data_real/data/real/pi_code/` dan tidak diubah.

| File | Isi |
|---|---|
| `stanley_field_rl.patch` | Patch terhadap `stanley_field.py` asli. Menambahkan `--controller rl`, `--rl-model`, `--rl-v`, dan memanggil `rl.reset()` selama mobil belum aktif (`armed`), sehingga state PPO-L tidak merayap selama hitungan mundur |
| `stanley_field_rl.py` | Hasil patch di atas yang diterapkan ke `pi_code/stanley_field.py`, sebagai rujukan. Bisa disalin langsung ke Pi sebagai pengganti patch |
| `stanley_field_rl_reset.patch` | Patch tambahan, hanya untuk Pi yang **sudah** dipasangi patch RL lama tanpa reset |
| `rl_steer.py` | `RLSteer`: forward MLP numpy (tanpa torch), keluaran sudut setir [rad] |
| `lane_obs.py` | Pembentuk observasi, identik dengan yang dipakai simulator |
| `policy_car_opt2_caps_s5.npz` | Bobot model laporan PPO-L CAPS s5, hasil ekspor `runs/car_opt2_t05s05_s5/val_best.pt` |

File `rl_steer.py`, `lane_obs.py`, `stanley_field_rl.patch`, dan `stanley_field_rl_reset.patch` adalah salinan dari
`deploy/`. Penjelasan lengkapnya ada di `deploy/README.md`.

## Pemasangan

```bash
# di laptop (folder fov_safe_rl)
scp deploy/pi_patch/* pi@<ip>:~/stanley_field/pi_patch/

# di Pi
cd ~/stanley_field
cp stanley_field.py stanley_field.py.bak
cp pi_patch/rl_steer.py pi_patch/lane_obs.py .
mkdir -p models && cp pi_patch/policy_car_opt2_caps_s5.npz models/
patch -p1 --dry-run < pi_patch/stanley_field_rl.patch && patch -p1 < pi_patch/stanley_field_rl.patch
```

Kalau patch ditolak dengan pesan "Reversed (or previously applied) patch", berarti Pi sudah memakai patch RL lama. Dalam
hal itu, terapkan `stanley_field_rl_reset.patch` saja dengan cara yang sama.

Di Pi tidak perlu torch. Kebutuhannya ada di `requirements_pi.txt`, dan semuanya sudah dipakai program Pi.

## Menjalankan

```bash
# cek arah setir di layar dulu, motor mati
python3 stanley_field.py --controller rl --rl-model models/policy_car_opt2_caps_s5.npz --dry-run
# jalan otomatis 5 s setelah start, berhenti setelah 30 s
python3 stanley_field.py --controller rl --rl-model models/policy_car_opt2_caps_s5.npz --rl-v 0.11 --headless --auto-start 5 --max-time 30
```

Catatan pemakaian:
- **`--rl-v`** adalah kecepatan nyata mobil, yaitu 0.11 m/s selama `rpm_min` = 75.
- **`vehicle.max_steer_deg`** harus 25. `RLSteer` menolak berjalan kalau nilainya lain.
- **Pengaman Stanley tetap berlaku.** Mobil berhenti bila garis hilang 8 frame, atau saat SPACE, `q`, atau Ctrl+C
  ditekan.
- **Hasil log.** Log ditulis ke `runs/<waktu>_rl_.../log.csv`. Analisis log ada di `tools/analisis_laporan/`.

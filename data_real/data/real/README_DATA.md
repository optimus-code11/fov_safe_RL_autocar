# Data mobil asli — asal-usul file

| Path | Asal |
|---|---|
| `run_20261121_194506/` | Folder run Pi apa adanya (`log.csv`, `config_used.yaml`, `video.mp4`): Stanley k=1.0, 21 Nov 2026 |
| `calib/bev.yaml`, `camera_calib.yaml`, `bev_check.png`, `error_validation.csv` | Folder `calib/` dari Pi (BEV dikalibrasi 27 Okt 2026, RMS 2.0 mm) |
| `pi_code/config.yaml` | `config.yaml` dari Pi (isinya sama dengan `run_20261121_194506/config_used.yaml` kecuali format) |
| `pi_code/actuator.py` | Versi Pi: pemetaan servo asimetris `servo_us_per_deg_left/right` (disalin dari Pi) |
| `pi_code/*` lainnya | Dari `stanley_field_v5` (kode Pi sebelumnya). Tidak semua diverifikasi identik dengan Pi saat run |
| `track_photo.png` | Foto lintasan dari atas |
| `track_waypoints_m.csv` | 32 pusat stiker dari foto, skala dari periode stiker 8.54 cm (diukur di BEV); x maju dari stiker pertama, y ke kiri |

**Sumber kebenaran parameter = `run_20261121_194506/config_used.yaml`** (L di sana 0.145 m; nilai ukur L = 0.135 m).

Catatan:
- `calib/error_validation.csv` TIDAK valid (CTE kamera ~1.2 cm di semua offset; mobil kemungkinan tidak digeser). Jangan dipakai.
- `video.mp4`: 960x360, 30 fps; kiri 640x360 = kamera mentah, kanan = panel BEV debug (ada overlay). Satu frame video = satu baris log.

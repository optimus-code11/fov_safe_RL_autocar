# Uji patch ROI & delay buatan (Opsi B)

`tests/pi_dryrun_harness.py`: `stanley_field.py --dry-run --headless --source raw.avi --auto-start 0.2` pada panel kamera mentah
video run identifikasi (1051 frame), jam palsu maju tepat 1/30 s per frame sehingga hasil deterministik.

| Uji | Hasil |
|---|---|
| kode Pi asli, 2 kali | `log.csv` identik (harness deterministik) |
| kode Pi asli vs patch `pi_patch_rl_roi_delay.patch`, opsi default (Stanley) | **identik byte demi byte** |
| patch lama `stanley_field_rl.patch` vs patch baru, `--controller rl --rl-v 0.11` | **identik byte demi byte** |
| `--roi-y-half 0.10` | stiker terdeteksi rata-rata 5.35 -> 4.18 per frame |
| `--roi-x-max 0.45` | 5.35 -> 2.52 per frame |
| `--extra-delay 2` | `delta_sent[k] = delta_rl[k-2]` (tergeser tepat 2 frame) |

`tests/test_optionB.py`: ROI simulator == `deploy/lane_detector.py` (2000 frame acak, 5 ROI); opsi default tidak mengubah preset
`car` (validasi) dan `car_train` (cost path acak); delay buatan di simulator = actuator_delay + extra_delay langkah.

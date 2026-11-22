# stanley_field — uji lapangan Stanley Controller (Raspberry Pi + Arduino)

Urutan pakai (detail di panduan):
1. `bash setup_pi.sh` lalu `source ~/venv-stanley/bin/activate`
2. Upload `arduino/car_bridge/car_bridge.ino` (sesuaikan pin), `python3 test_actuators.py`
3. Kalibrasi kamera: `python3 capture_checkerboard.py` -> `python3 calibrate_camera.py`
4. Kalibrasi BEV: susun tag 0-3 sesuai `config.yaml` -> `python3 bev_calibrate.py`
5. Setel warna lajur: `python3 tune_lane.py`
6. Uji kering: `python3 stanley_field.py --dry-run`
7. Validasi error kamera: `python3 measure_error.py`
8. Uji jalan: `python3 stanley_field.py` (Stanley di Pi) atau `python3 stanley_field.py --udp` (Stanley di Simulink, sesuai KAK)
   lalu `python3 analyze_run.py runs/<folder>` -> metrik + cek LULUS/GAGAL kriteria KAK
Tanpa Simulink: `python3 simulink_mock.py --pi-ip <ip-pi>` di laptop meniru Simulink.
YOLO: `yolo_capture.py` -> label -> latih -> `yolo_detect.py`

Uji tanpa hardware: `python3 tests/synthetic_test.py ~/apriltag-imgs/tag36h11`
Konvensi: X maju, Y kiri, origin = tengah poros depan; CTE + = garis di kiri mobil; setir + = belok kiri.

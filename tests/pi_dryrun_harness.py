"""Jalankan stanley_field.py (kode Pi) secara deterministik di PC: jam palsu maju 1/30 s per frame kamera.

  python tests/pi_dryrun_harness.py <folder_pi> -- --dry-run --headless --source raw.avi --auto-start 0.2 [...]
Folder Pi harus berisi kode Pi + config.yaml + calib/. Log tertulis di <folder_pi>/runs/<...>/log.csv.
Dipakai untuk membuktikan bahwa patch dengan opsi default menghasilkan log IDENTIK dengan kode asli.
"""
import os
import sys
import time


def main():
    i = sys.argv.index("--")
    pi_dir, args = os.path.abspath(sys.argv[1]), sys.argv[i + 1:]
    os.chdir(pi_dir)
    sys.path.insert(0, pi_dir)
    clock = {"t": 1_000_000.0}
    time.time = lambda: clock["t"]
    time.sleep = lambda s: None
    import common
    orig_read = common.Camera.read

    def read(self):
        clock["t"] += 1.0 / 30.0
        return orig_read(self)

    common.Camera.read = read
    sys.argv = ["stanley_field.py"] + args
    import stanley_field
    stanley_field.main()


if __name__ == "__main__":
    main()

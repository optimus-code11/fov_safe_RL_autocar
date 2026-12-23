"""Dry-run kode Pi (versi deploy/) pada video kamera mentah run identifikasi, deterministik (tests/pi_dryrun_harness.py).

  python tools/pi_dryrun.py --work <folder kerja> -- --controller rl --rl-model models/policy_car_opt_a_s2.npz --rl-v 0.11

Membangun <work>/pi: salinan data_real/.../pi_code + deploy/stanley_field.py, deploy/lane_detector.py, deploy/rl_steer.py,
deploy/lane_obs.py, calib/ dan deploy/models/. Video mentah (panel kiri 640x360 dari video.mp4 run identifikasi) dibuat sekali ke
<work>/raw.avi. Argumen setelah "--" diteruskan ke stanley_field.py (selalu ditambah --dry-run --headless --source raw.avi
--auto-start 0.2). Mencetak folder log + ringkasan (frame, lock, delta).
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def build(work):
    from car_model import data_dir, run_dir
    pi = os.path.join(work, "pi")
    if not os.path.isdir(pi):
        shutil.copytree(os.path.join(data_dir(), "pi_code"), pi, ignore=shutil.ignore_patterns("__pycache__", "runs"))
        for f in ("stanley_field.py", "lane_detector.py", "rl_steer.py", "lane_obs.py"):
            shutil.copyfile(os.path.join(ROOT, "deploy", f), os.path.join(pi, f))
        shutil.copytree(os.path.join(data_dir(), "calib"), os.path.join(pi, "calib"))
    shutil.copytree(os.path.join(ROOT, "deploy", "models"), os.path.join(pi, "models"), dirs_exist_ok=True)
    raw = os.path.join(work, "raw.avi")
    if not os.path.exists(raw):
        import cv2
        cap = cv2.VideoCapture(os.path.join(run_dir(), "video.mp4"))
        vw = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"FFV1"), 30, (640, 360))
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            vw.write(fr[:, :640])
        vw.release()
    return pi, raw


def run(work, args):
    pi, raw = build(work)
    before = set(glob.glob(os.path.join(pi, "runs", "*")))
    cmd = [sys.executable, os.path.join(ROOT, "tests", "pi_dryrun_harness.py"), pi, "--", "--dry-run", "--headless",
           "--source", raw, "--auto-start", "0.2"] + list(args)
    p = subprocess.run(cmd, capture_output=True, text=True)
    new = sorted(set(glob.glob(os.path.join(pi, "runs", "*"))) - before)
    if p.returncode != 0 or not new:
        print(p.stdout[-2000:], p.stderr[-4000:])
        raise SystemExit(f"dry-run gagal (kode {p.returncode})")
    import csv
    rows = list(csv.DictReader(open(os.path.join(new[-1], "log.csv"))))
    lock = np.array([float(r["has_lock"]) for r in rows])
    d = np.degrees([float(r["delta_sent_rad"]) for r in rows])
    print(f"OK: {new[-1]}\n  {len(rows)} baris log, lock {100 * lock.mean():.1f} %, delta_sent min/maks {d.min():.1f}/{d.max():.1f} deg")
    return new[-1]


if __name__ == "__main__":
    i = sys.argv.index("--") if "--" in sys.argv else len(sys.argv)
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    a = ap.parse_args(sys.argv[1:i])
    run(a.work, sys.argv[i + 1:])

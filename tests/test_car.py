"""Uji model mobil: python tests/test_car.py

1. lane_obs.LaneFinish identik dengan pi_code LaneDetector._finish (stiker acak, urutan frame, lompatan CTE).
2. CarCamera.warp identik dengan pi_code BEVCalibrator.warp.
3. Preset car hanya jalan lewat CarEnv; CarEnv + PiStanley di lintasan nyata selesai tanpa error.
4. ObsBuilder: layout & normalisasi sama dengan FovPathEnv._obs (tanpa noise).
"""
import importlib.util
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from car_model import CarCamera, data_dir, load_run_config, read_video_frames  # noqa: E402
from lane_obs import LaneFinish  # noqa: E402


def load_pi(name):
    p = os.path.join(data_dir(), "pi_code")
    if p not in sys.path:
        sys.path.append(p)
    spec = importlib.util.spec_from_file_location("pi_" + name, os.path.join(p, name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_finish_equivalence(n_seq=300, seq_len=40):
    ld = load_pi("lane_detector")
    cfg = load_run_config()

    class FakeBev:
        ppm = 400.0

    rng = np.random.default_rng(0)
    n_cmp = 0
    for seq in range(n_seq):
        det = ld.LaneDetector(cfg["lane"], FakeBev())
        mine = LaneFinish.from_lane_cfg(cfg["lane"])
        yolo = seq % 5 == 0
        base_y, base_a = rng.normal(0, 0.05), rng.normal(0, 0.3)
        for k in range(seq_len):
            n = int(rng.integers(0, 5))
            dashes = []
            jump = rng.random() < 0.15
            for _ in range(n):
                X = rng.uniform(0.15, 0.9)
                Y = base_y + X * math.tan(base_a) + rng.normal(0, 0.01) + (rng.normal(0, 0.15) if jump else 0)
                a = base_a + rng.normal(0, 0.3 if rng.random() < 0.3 else 0.05)
                d = None if yolo else np.array([math.cos(a), math.sin(a)])
                if d is not None and d[0] < 0:
                    d = -d
                dashes.append((np.array([X, Y]), d))
            r = ld.LaneResult()
            r.mask = None
            ref = det._finish(r, None, [(p, d, None) for p, d in dashes], 0.4, False)
            got = mine([(p.copy(), None if d is None else d.copy()) for p, d in dashes], 0.4)
            for f in ("has_lock", "n_dashes"):
                assert getattr(ref, f) == getattr(got, f), (seq, k, f, getattr(ref, f), getattr(got, f))
            for f in ("cte", "he", "lookahead_lat"):
                assert abs(getattr(ref, f) - getattr(got, f)) < 1e-12, (seq, k, f)
            assert (det.last_cte is None) == (mine.last_cte is None)
            n_cmp += 1
            base_y += rng.normal(0, 0.01)
    print(f"[OK] LaneFinish == LaneDetector._finish ({n_cmp} frame)")


def test_warp():
    bc_mod = load_pi("bev_calibrator")
    cam = CarCamera()
    bc = bc_mod.BEVCalibrator(cam.cfg, cam.K, cam.D.reshape(1, -1))
    bc.load(os.path.join(data_dir(), "calib", "bev.yaml"))
    for _, raw in read_video_frames(start=300, stop=301):
        assert np.array_equal(bc.warp(raw), cam.warp(raw))
    print("[OK] CarCamera.warp == BEVCalibrator.warp")


def test_env():
    from config import PRESETS
    from car_env import CarEnv, PiStanley, run_car_episode
    from fov_env import FovPathEnv
    cfg = PRESETS["car"]()
    try:
        FovPathEnv(cfg)
        raise AssertionError("FovPathEnv seharusnya menolak preset car")
    except ValueError:
        pass
    try:
        PRESETS["toy"](g_left=1.2)
        raise AssertionError("opsi mobil seharusnya ditolak untuk preset toy")
    except ValueError:
        pass
    from validate_car import build_track
    tr = build_track()
    env = CarEnv(cfg, eval_mode=True, track=tr["path"], dash_s0=tr["dash_s0"], init_pose=tr["pose"](0.0, 0.0, 0.0))
    lg = run_car_episode(env, PiStanley())
    assert lg["steps"] > 100, lg["steps"]
    print(f"[OK] CarEnv + PiStanley: {lg['steps']} langkah, reached={lg['reached']}, "
          f"RMS ct {100*np.sqrt(np.mean(lg['ct']**2)):.2f} cm")
    # training-mode smoke (path acak + DR)
    cfg2 = PRESETS["car"](act_delay_range=(0, 2), g_range=(0.8, 1.2), noise_pos=0.003, noise_dir_deg=2)
    env2 = CarEnv(cfg2)
    o, _ = env2.reset(seed=1)
    for _ in range(50):
        o, r, te, tr_, info = env2.step(np.array([0.1]))
        assert np.all(np.isfinite(o)) and np.isfinite(r)
        if te or tr_:
            break
    print("[OK] CarEnv mode training (path acak, DR) berjalan")


def test_obs_layout():
    from lane_obs import LaneMeas, ObsBuilder
    ob = ObsBuilder(0.4, math.radians(30), math.radians(25), obs_version=2)
    ln = LaneMeas()
    ln.has_lock, ln.cte, ln.he, ln.lookahead_lat = True, 0.02, 0.1, 0.05
    o = ob(ln, math.radians(5), 0.2)
    exp = [0.1 / (math.pi / 4), math.asin(0.05 / 0.4) / math.radians(30), 0.02 / 0.4, 0.1 / (math.pi / 2), 0.2, 0.2, 1.0, 0.0]
    assert np.allclose(o, exp, atol=1e-6), (o, exp)
    ln2 = LaneMeas()                       # lock hilang -> nilai ditahan
    o2 = ob(ln2, math.radians(5), 0.2)
    assert np.allclose(o2[:4], o[:4])
    print("[OK] ObsBuilder layout & tahan nilai saat lock hilang")


if __name__ == "__main__":
    test_finish_equivalence()
    test_warp()
    test_obs_layout()
    test_env()

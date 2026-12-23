"""Uji Opsi B: python tests/test_optionB.py

1. ROI simulator (CarEnv._roi_ok + LaneFinish) == ROI di deploy/lane_detector.py (LaneDetector._finish dengan lane.roi_*),
   untuk stiker acak dan beberapa ROI (termasuk default None = tanpa ROI).
2. Opsi default tidak mengubah preset car / car_train: hasil deterministik sama dengan hasil yang tersimpan
   (validasi tahap C dan cost di path acak training).
3. Delay buatan di simulator: delta_phys tertunda tepat extra_delay langkah lebih lama.
"""
import importlib.util
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)


def test_roi_equivalence():
    from car_model import load_run_config
    from lane_obs import LaneFinish
    spec = importlib.util.spec_from_file_location("deploy_lane_detector", os.path.join(HERE, "deploy", "lane_detector.py"))
    ld = importlib.util.module_from_spec(spec)
    sys.modules["deploy_lane_detector"] = ld
    spec.loader.exec_module(ld)

    class FakeBev:
        ppm = 400.0

    class FakeEnv:
        pass

    from car_env import CarEnv
    rng = np.random.default_rng(5)
    n = 0
    for roi in [(None, None, None), (0.15, None, None), (0.10, None, None), (None, None, 0.45), (0.25, 0.2, 0.6)]:
        cfg = dict(load_run_config()["lane"])
        cfg.update(roi_y_half_m=roi[0], roi_x_min_m=roi[1], roi_x_max_m=roi[2])
        det = ld.LaneDetector(cfg, FakeBev())
        fin = LaneFinish.from_lane_cfg(cfg)
        fe = FakeEnv()
        fe.roi = roi
        for k in range(400):
            dashes = []
            for _ in range(int(rng.integers(0, 6))):
                p = np.array([rng.uniform(0.15, 0.9), rng.normal(0, 0.12)])
                a = rng.normal(0, 0.4)
                d = np.array([math.cos(a), math.sin(a)])
                dashes.append((p, d if d[0] >= 0 else -d))
            r = ld.LaneResult()
            r.mask = None
            ref = det._finish(r, None, [(p, d, None) for p, d in dashes], 0.4, False)
            got = fin([(p, d) for p, d in dashes if CarEnv._roi_ok(fe, p)], 0.4)
            assert (ref.has_lock, ref.n_dashes) == (got.has_lock, got.n_dashes), (roi, k)
            assert abs(ref.cte - got.cte) < 1e-12 and abs(ref.he - got.he) < 1e-12
            n += 1
    print(f"[OK] ROI simulator == deploy/lane_detector.py ({n} frame, 5 ROI)")


def test_defaults_unchanged():
    from validate_car import _mc_one
    f = json.load(open(os.path.join(HERE, "results/car/validation/fit.json")))
    c = f["stage_c"]
    st, _ = _mc_one((c["params"], c["mode"], None, 0, False))
    old = c["deterministic"]
    assert all(abs(st[k] - old[k]) < 1e-12 if isinstance(old[k], float) else st[k] == old[k] for k in old)
    from analysis_car_feasible import _cost_job
    rows = json.load(open(os.path.join(HERE, "results/car/feasible/costs_training_dist.json")))["rows"]
    rl = [x for x in rows if x["spec"][0] == "rl"][:3]
    # checkpoint RL lama (runs/car_v2abs_*) tidak di-commit di main (docs/daftar_run.md): baris RL dilewati bila tidak ada
    rl_ok = [x for x in rl if os.path.exists(os.path.join(HERE, x["spec"][1]))]
    for r in rows[:3] + rl_ok:
        got = _cost_job((tuple(r["spec"]), r["seed"]))
        assert abs(got["Jc"] - r["Jc"]) < 1e-9 and abs(got["Je"] - r["Je"]) < 1e-9 and got["steps"] == r["steps"], r
    skip = f" ({len(rl) - len(rl_ok)} baris RL dilewati: checkpoint {rl[0]['spec'][1]} tidak ada)" if len(rl_ok) < len(rl) else ""
    print("[OK] opsi default: preset car (validasi) dan car_train (cost path acak) identik dengan hasil tersimpan" + skip)


def test_extra_delay():
    from car_env import PiStanley, run_car_episode
    from config import PRESETS
    from validate_car import real_track_env
    base = dict(noise_dir_deg=0, spike_prob=0, v_fluct_std=0)
    lg0 = run_car_episode(real_track_env(PRESETS["car"](**base)), PiStanley(), max_steps=200)
    for e in (1, 2):
        cfg = PRESETS["car"](extra_delay_frames=e, **base)
        env = real_track_env(cfg)
        lg = run_car_episode(env, PiStanley(), max_steps=200)
        assert env.delay == cfg.car.actuator_delay + e
        # lintasan sama sebelum aksi pertama berdampak; delta_phys(k) = g * delta_sent(k - d - e)
        d = env.delay
        k = np.arange(d + 1, 150)
        g = np.where(lg["delta_sent"][k - d] > 0, cfg.car.g_left, cfg.car.g_right)
        assert np.allclose(lg["delta_phys"][k], g * lg["delta_sent"][k - d])
    print("[OK] delay buatan: delta_phys tertunda actuator_delay + extra_delay langkah")


if __name__ == "__main__":
    test_roi_equivalence()
    test_defaults_unchanged()
    test_extra_delay()

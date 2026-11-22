"""Ekspor lintasan nyata + model kamera + log referensi Stanley (preset car) untuk uji kesetaraan MATLAB.

  python tools/export_car_mat.py          # -> matlab/car_track.mat dan matlab/car_ref_python.mat
Lalu di MATLAB (folder matlab/):  test_car_equivalence

Referensi: Stanley k = 1.0 (PiStanley) di lintasan nyata terpilih, tanpa noise detektor dan tanpa fluktuasi
kecepatan (deterministik), kecepatan model ramp (v_ss 0.110, t0 0.49 s, tau 2.08 s), dt tetap 1/30 s.
"""
import os
import sys

import numpy as np
from scipy.io import savemat

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def main():
    from car_env import PiStanley, run_car_episode
    from config import PRESETS
    from validate_car import real_track_env
    cfg = PRESETS["car"](noise_pos=0.0, noise_dir_deg=0.0, spike_prob=0.0, v_fluct_std=0.0)
    env = real_track_env(cfg)
    lg = run_car_episode(env, PiStanley(), seed=0)
    env.reset(seed=0)
    cam = env.cam
    c, veh = cfg.car, cfg.vehicle
    track = dict(xy=env.path.xy, s=env.path.s, dash_xy=env.dash_xy, dash_hd=env.dash_hd, dash_s=env.dash_s,
                 init_pose=np.array(env.init_pose, dtype=float),
                 vis=cam._vis.astype(np.uint8), vis_x_min=cam.x_min, vis_y_half=cam.y_half, vis_res=cam._res)
    savemat(os.path.join(ROOT, "matlab", "car_track.mat"), track, do_compression=True)
    ref = {k: lg[k] for k in ("x", "y", "theta", "delta_sent", "delta_phys", "cte_meas", "he_meas", "has_lock",
                              "n_dashes", "v", "t", "lost", "ct")}
    ref.update(steps=lg["steps"], reached=lg["reached"], failed=lg["failed"])
    savemat(os.path.join(ROOT, "matlab", "car_ref_python.mat"), ref, do_compression=True)
    print(f"Python: {lg['steps']} langkah, reached={lg['reached']}, "
          f"RMS CTE terukur {100*np.sqrt(np.mean(lg['cte_meas'][lg['has_lock']>0]**2)):.3f} cm")
    print("-> matlab/car_track.mat, matlab/car_ref_python.mat")
    print("Parameter yang dipakai (harus sama dengan matlab/params_car.m):")
    print(f"  L={veh.L} dt={veh.dt} delta_max={np.degrees(veh.delta_max)} rate={c.steer_rate_deg_s} rho={veh.rho}")
    print(f"  delay={c.actuator_delay} gL={c.g_left} gR={c.g_right} v_ss={c.v_ss} t0={c.v_t0} tau={c.v_tau}")


if __name__ == "__main__":
    main()

"""Uji deploy: python tests/test_deploy.py [--ckpt runs/car_v2abs_s1/best.pt]

Untuk urutan pengukuran yang SAMA (episode simulator di lintasan nyata, dengan noise, 3 kecepatan):
  1. observasi deploy (RLSteer.observe, dari LaneMeas + sudut terkirim sebelumnya + a_prev via commit) == observasi env;
  2. delta deploy (numpy) == delta simulator (RLPolicy torch), |selisih| < 1e-6 rad di setiap langkah;
  3. deploy/lane_obs.py identik dengan lane_obs.py.
Logika "tahan setir saat lock hilang" + commit ditiru persis seperti deploy/stanley_field.py.
"""
import argparse
import filecmp
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "deploy"))


def run(ckpt):
    from tools.export_policy_npz import export
    from config import PRESETS
    from controllers import RLPolicy
    from validate_car import real_track_env
    npz = os.path.join(tempfile.mkdtemp(), "policy.npz")
    export(ckpt, npz)
    from rl_steer import RLSteer
    assert filecmp.cmp(os.path.join(ROOT, "lane_obs.py"), os.path.join(ROOT, "deploy", "lane_obs.py"), shallow=False)
    pol = RLPolicy(ckpt)
    worst_obs, worst_d, n_total, n_lost = 0.0, 0.0, 0, 0
    for v in (0.11, 0.2, 0.3):
        env = real_track_env(PRESETS["car_train"](), v_override=v)
        obs, _ = env.reset(seed=7)
        rl = RLSteer(npz, v_obs=v, max_steer_deg=25)
        last_sent = env.delta
        done = False
        while not done:
            cmd_sim = env.rl_command(pol.act(obs)[0], pol.act_filter_beta)     # (+ filter orde-1 bila policy memakainya)
            o_dep = rl.observe(env.lane, last_sent)
            worst_obs = max(worst_obs, float(np.max(np.abs(o_dep - obs))))
            if env.lane.has_lock:                            # stanley_field.py: act hanya bila lock
                cmd_dep = rl.filtered(rl.action(o_dep))
                worst_d = max(worst_d, abs(cmd_dep - cmd_sim))
                final = cmd_dep
            else:
                final = env.steer_rl.y                       # tahan setir
                n_lost += 1
            obs, r, te, tr, info = env.step_delta(cmd_sim)
            rl.commit(final)
            last_sent = info["delta_sent"]
            n_total += 1
            done = te or tr
    print(f"{n_total} langkah ({n_lost} tanpa lock): max |obs deploy - obs sim| = {worst_obs:.2e}, "
          f"max |delta deploy - delta sim| = {worst_d:.2e} rad")
    assert worst_obs < 1e-6, worst_obs
    assert worst_d < 1e-6, worst_d
    assert abs(rl.beta - pol.act_filter_beta) < 1e-12, (rl.beta, pol.act_filter_beta)
    print(f"filter orde-1: beta = {rl.beta}")
    print("[OK] deploy/rl_steer.py identik dengan simulator (< 1e-6)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "runs", "car_v2abs_s1", "best.pt"))
    run(ap.parse_args().ckpt)

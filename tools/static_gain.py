"""Uji "gain statis" policy deploy (.npz) dengan rantai umpan balik yang SAMA dengan stanley_field.py + rl_steer.py.

  python tools/static_gain.py                                   # policy uji mobil Des 2026 (caps_s5, opt_a_s2)
  python tools/static_gain.py --npz deploy/models/x.npz --steps 30 --cte -0.025 -0.02 0.02

Observasi tetap: garis lurus sejajar mobil dengan offset cte (he = 0, lookahead_lat = cte), v_obs = 0.11, lock selalu ada.
Per langkah (dt = 1/30 s): delta_cmd = rl.act(res, last_delta_sent) -> RateLimiter Pi (200 deg/s) -> saturasi 25 deg
(= delta_sent) -> rl.commit(delta_cmd); last_delta_sent = delta_sent. Ini juga yang terjadi di Pi selama hitungan
mundur auto-start (mobil diam, policy tetap dihitung; TEMUAN.md temuan 1).
Pembanding: Stanley-Pi pada observasi yang sama (speed_profile + stanley_steer dari pi_code; tidak bergantung umpan balik).
Target model baru: |delta akhir| <= 2 x |Stanley-Pi| dan konvergen (|d delta| langkah terakhir < 0.05 deg, tidak saturasi).
"""
import argparse
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "deploy"))

DEFAULT = ["deploy/models/policy_car_opt2_caps_s5.npz", "deploy/models/policy_car_opt_a_s2.npz"]
DT = 1 / 30


class Res:
    """Pengganti LaneResult Pi (field yang dibaca rl_steer / lane_obs)."""

    def __init__(self, cte, he=0.0):
        self.has_lock, self.cte, self.he, self.lookahead_lat, self.n_dashes = True, float(cte), float(he), float(cte), 4


def run(npz, cte, he=0.0, steps=30, v_obs=0.11, rate_deg_s=200.0, max_steer_deg=25.0):
    from car_env import pi_controllers
    from rl_steer import RLSteer
    pi = pi_controllers()
    rl = RLSteer(os.path.join(ROOT, npz), v_obs=v_obs, max_steer_deg=max_steer_deg)
    lim = pi.RateLimiter(math.radians(rate_deg_s))
    mx = math.radians(max_steer_deg)
    last_sent, traj = 0.0, []
    for _ in range(steps):
        cmd = rl.act(Res(cte, he), last_sent)
        sent = max(-mx, min(mx, lim(cmd, DT)))
        rl.commit(cmd)
        last_sent = sent
        traj.append(math.degrees(sent))
    first = traj[0] if traj else 0.0
    return dict(first_cmd_deg=math.degrees(RLSteer(os.path.join(ROOT, npz), v_obs=v_obs).act(Res(cte, he), 0.0)),
                traj_deg=traj, final_deg=traj[-1], first_sent_deg=first,
                last_step_deg=abs(traj[-1] - traj[-2]) if len(traj) > 1 else 0.0)


def stanley_pi(cte, he=0.0):
    from car_env import pi_controllers
    from config import CarConfig
    pi = pi_controllers()
    c = dict(CarConfig().pi_controller)
    return math.degrees(pi.stanley_steer(cte, he, pi.speed_profile(cte, he, c), c["k"], c["k_soft"], c["heading_gain"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", nargs="*", default=DEFAULT)
    ap.add_argument("--cte", nargs="*", type=float, default=[-0.025, -0.02, 0.02])
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--v-obs", type=float, default=0.11)
    ap.add_argument("--out", default="results/car/noise_dec/static_gain.json")
    a = ap.parse_args()
    res = dict(steps=a.steps, v_obs=a.v_obs, dt=DT, rows=[])
    print(f"Observasi tetap he = 0, v_obs = {a.v_obs}, {a.steps} langkah x {DT * 1000:.1f} ms (umpan balik seperti rl_steer.py)")
    print(f"{'policy':34s} {'cte[cm]':>7s} {'act(0)':>7s} {'d@1':>6s} {'d@5':>6s} {'d@10':>6s} {'d@30':>6s} "
          f"{'Stanley':>7s} {'rasio':>6s} {'|dd| akhir':>10s}  target")
    for npz in a.npz:
        for cte in a.cte:
            r = run(npz, cte, steps=a.steps, v_obs=a.v_obs)
            st = stanley_pi(cte)
            tr = r["traj_deg"]
            ratio = abs(r["final_deg"]) / max(abs(st), 1e-9)
            conv = r["last_step_deg"] < 0.05 and abs(r["final_deg"]) < 0.95 * 25
            ok = ratio <= 2.0 and conv
            res["rows"].append(dict(npz=npz, cte=cte, stanley_deg=st, ratio=ratio, converged=conv, target_ok=ok, **r))
            pick = lambda i: tr[min(i, len(tr)) - 1]   # noqa: E731
            print(f"{os.path.basename(npz)[:34]:34s} {100 * cte:7.1f} {r['first_cmd_deg']:7.2f} {pick(1):6.2f} {pick(5):6.2f} "
                  f"{pick(10):6.2f} {pick(30):6.2f} {st:7.2f} {ratio:6.2f} {r['last_step_deg']:10.3f}  "
                  f"{'LULUS' if ok else 'GAGAL'}{'' if conv else ' (tidak konvergen)'}")
    os.makedirs(os.path.dirname(os.path.join(ROOT, a.out)), exist_ok=True)
    json.dump(res, open(os.path.join(ROOT, a.out), "w"), indent=1)


if __name__ == "__main__":
    main()

"""Bandingkan varian policy (ablation) untuk analisis steady-state CTE.

  python compare_variants.py --out results/paper/variants
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis_steady_state import circle_waypoints, run_fixed, straight_waypoints
from controllers import RLPolicy, Stanley, run_episode
from evaluate import eval_cfg, metrics
from fov_env import FovPathEnv

VARIANTS = [
    ("Stanley (ke=12)", None, "#1f6fd1", "-"),
    ("PPO-L v1 (awal)", "runs/paper/best.pt", "#d6372b", "-"),
    ("PPO-L + simetris", "runs/paper_sym/best.pt", "#e08a1e", "-"),
    ("PPO-L + simetris + reward v2", "runs/paper_sym_r2/best.pt", "#2a9d4b", "-"),
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/paper/variants")
    p.add_argument("--v", type=float, default=10.0)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    base_cfg = eval_cfg("paper", False)
    amax = base_cfg.vehicle.alpha_max
    ctrls = [(n, Stanley(12.0) if ck is None else RLPolicy(ck), c, ls) for n, ck, c, ls in VARIANTS
             if ck is None or os.path.exists(ck)]
    res, logs = {}, {}
    radii = [15, 20, 30, 40, 60, 80, 120]

    for n, ctrl, _, _ in ctrls:
        # env tiap policy memakai cfg_overrides checkpoint-nya (obs_version, err_norm, ...)
        cfg = eval_cfg("paper", False, overrides=getattr(ctrl, "cfg_overrides", None))
        cfg.max_steps = 5000
        lg = run_episode(FovPathEnv(cfg, eval_mode=True, v_override=a.v), ctrl, seed=0)
        logs[n] = lg
        m = metrics(lg, amax)
        tail = lg["t"] >= lg["t"][-1] - 2.0
        m["ct_last2s_mean"] = float(np.mean(lg["ct"][tail]))
        m["straight_e_ss"] = run_fixed(cfg, straight_waypoints(offset=1.0), ctrl, a.v)[1]
        circ = {}
        for R in radii:
            eL = -run_fixed(cfg, circle_waypoints(R, left=True), ctrl, a.v)[1]
            eR = run_fixed(cfg, circle_waypoints(R, left=False), ctrl, a.v)[1]
            circ[R] = dict(kiri=eL, kanan=eR)
        m["circle_inside"] = circ
        # robustness: pelanggaran FOV di kecepatan 5..20 m/s
        viol = []
        for vs in np.linspace(5, 20, 7):
            viol.append(metrics(run_episode(FovPathEnv(cfg, eval_mode=True, v_override=float(vs)), ctrl), amax)["fov_violation_steps"])
        m["fov_viol_speed_5_20"] = viol
        res[n] = m
        print(f"{n:30s} RMS e={m['rms_ct']:.3f}  e(2s akhir)={m['ct_last2s_mean']:+.3f}  e_lurus={m['straight_e_ss']:+.3f}  "
              f"max|a|={m['max_alpha_deg']:5.1f}  langgar={m['fov_violation_steps']:3d}  langgar(v5..20)={viol}")
        print(" " * 30 + " lingkaran (ke dalam) kiri/kanan: " +
              "  ".join(f"R{R}:{circ[R]['kiri']:+.2f}/{circ[R]['kanan']:+.2f}" for R in radii))

    fig, axs = plt.subplots(1, 3, figsize=(17, 4.6))
    for n, _, c, ls in ctrls:
        axs[0].plot(logs[n]["t"], logs[n]["ct"], color=c, ls=ls, lw=1.5, label=n)
        axs[1].plot(logs[n]["t"], np.rad2deg(logs[n]["alpha"]), color=c, ls=ls, lw=1.5, label=n)
        k = np.array([1 / R for R in radii])
        axs[2].plot(k, [res[n]["circle_inside"][R]["kiri"] for R in radii], "o-", color=c, ms=4)
        axs[2].plot(k, [res[n]["circle_inside"][R]["kanan"] for R in radii], "s--", color=c, ms=4)
    for s in (1, -1):
        axs[1].axhline(s * np.rad2deg(amax), color="k", ls="--", lw=1)
    axs[0].axhline(0, color="0.5", lw=0.8); axs[2].axhline(0, color="0.5", lw=0.8)
    axs[0].set_title("Cross-track error di path paper"); axs[0].set_ylabel("CTE (m)"); axs[0].set_xlabel("Waktu (s)")
    axs[1].set_title("Sudut look-ahead α di path paper"); axs[1].set_ylabel("α (deg)"); axs[1].set_xlabel("Waktu (s)")
    axs[2].set_title("Steady-state CTE di lingkaran (o = belok kiri, □ = kanan)")
    axs[2].set_xlabel("Kelengkungan 1/R (1/m)"); axs[2].set_ylabel("CTE ke dalam tikungan (m)")
    axs[0].legend(fontsize=8)
    for ax in axs:
        ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{a.out}/variants.png", dpi=150)
    json.dump(res, open(f"{a.out}/variants.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()

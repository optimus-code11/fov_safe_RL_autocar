"""Analisis steady-state cross-track error (CTE) policy RL vs Stanley.

  python analysis_steady_state.py --ckpt runs/paper/best.pt --ke 12 --out results/paper/steady_state

1) Linearisasi policy di o = 0:  mu(o) ~ mu0 + sum_i K_i o_i   (finite difference)
2) Uji lingkaran radius R tetap (belok kiri & kanan) dan jalan lurus dengan offset awal:
   CTE steady-state = rata-rata CTE di 30% akhir lintasan
3) Bandingkan dengan:
   - e_pp  = rho^2 / (2R)               offset geometris bila alpha = 0 (pure pursuit)
   - e_rew = argmax reward steady-state (kendaraan di lingkaran konsentris, psi = 0)
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from controllers import RLPolicy, Stanley, run_episode
from evaluate import COL, eval_cfg
from fov_env import FovPathEnv, obs_names


def circle_waypoints(R, sweep_deg=270, n=300, left=True):
    ph = np.linspace(0, np.deg2rad(sweep_deg), n)
    s = 1 if left else -1
    return np.c_[R * np.sin(ph), s * R * (1 - np.cos(ph))]


def straight_waypoints(length=150, offset=1.0):
    # kendaraan start di (0,0) heading 0; path digeser 'offset' ke kiri
    return np.c_[np.linspace(-1, length, 50), np.full(50, offset)]


def reward_optimal_offset(R, cfg):
    rho, am = cfg.vehicle.rho, cfg.vehicle.alpha_max
    es = np.linspace(-1.5, 2.5, 40001)
    r = R - es
    y = (rho ** 2 + r ** 2 - R ** 2) / (2 * r)
    a = np.arcsin(np.clip(y / rho, -1, 1))
    if cfg.err_norm == "abs":
        x = es / cfg.e_ref
        pen_e = cfg.w_e * (x ** 2 if cfg.err_shape == "quad" else np.abs(x) + x ** 2)
    else:
        pen_e = cfg.w_e * (es / rho) ** 2
    tot = -cfg.w_alpha * (a / am) ** 2 - pen_e + cfg.w_prog * R / r
    return float(es[tot.argmax()]), es, tot


def run_fixed(cfg, wp, ctrl, v, start=None):
    env = FovPathEnv(cfg, eval_mode=True, waypoints=wp, v_override=v)
    lg = run_episode(env, ctrl, seed=0)
    n = len(lg["ct"])
    tail = slice(int(0.7 * n), n)
    return lg, float(np.mean(lg["ct"][tail])), float(np.rad2deg(np.mean(lg["alpha"][tail]))), \
        float(np.rad2deg(np.mean(lg["delta"][tail])))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="runs/paper/best.pt")
    p.add_argument("--ke", type=float, default=12.0)
    p.add_argument("--v", type=float, default=10.0)
    p.add_argument("--out", default="results/paper/steady_state")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rl = RLPolicy(a.ckpt)
    cfg = eval_cfg("paper", False, overrides=rl.cfg_overrides)   # obs_version, err_norm, ... dari checkpoint
    cfg.max_steps = 5000
    dmax = np.rad2deg(cfg.vehicle.delta_max)
    out = {}

    # ---------------- 1) linearisasi policy
    names = obs_names(rl.obs_version)
    i_v = names.index("v/v_nom")
    o0 = np.zeros(rl.obs_dim, np.float32); o0[i_v] = 1.0
    mu0 = float(rl.act(o0)[0]) * dmax
    K = {}
    for i, nm in enumerate(names):
        if i == i_v:
            continue
        h = 0.02
        op, om = o0.copy(), o0.copy(); op[i] += h; om[i] -= h
        K[nm] = float((rl.act(op)[0] - rl.act(om)[0]) / (2 * h) * dmax)   # deg per unit obs
    out["mu0_deg"], out["gains_deg_per_unit_obs"] = mu0, K
    print(f"mu(0) = {mu0:+.2f} deg  (bias: belok {'kanan' if mu0 < 0 else 'kiri'} saat semua error nol)")
    for nm, k in K.items():
        print(f"  dDelta/d[{nm:16s}] = {k:+8.2f} deg per satuan obs")

    # ---------------- 2) uji lingkaran & lurus
    radii = [15, 20, 30, 40, 60, 80, 120]
    rows = []
    for R in radii:
        e_rew, _, _ = reward_optimal_offset(R, cfg)
        for left in (True, False):
            wp = circle_waypoints(R, left=left)
            r = dict(R=R, dir="kiri" if left else "kanan", e_pp=cfg.vehicle.rho ** 2 / (2 * R), e_rew=e_rew)
            for nm, c in [("RL", rl), ("Stanley", Stanley(a.ke))]:
                _, e, al, de = run_fixed(cfg, wp, c, a.v)
                # tanda: CTE positif = path di kiri. Di belokan kiri, 'potong ke dalam' = path di kanan -> CTE<0
                inside = -e if left else e
                r[f"{nm}_e_inside"], r[f"{nm}_alpha"], r[f"{nm}_delta"] = inside, al, de
            rows.append(r)
            print(f"R={R:4d} {r['dir']:5s}: RL e_dalam={r['RL_e_inside']:+.3f}  Stanley e_dalam={r['Stanley_e_inside']:+.3f}"
                  f"  | e_pp={r['e_pp']:.3f}  e_reward*={e_rew:.3f}")
    out["circles"] = rows

    straight = {}
    for off in (1.0, -1.0):
        for nm, c in [("RL", rl), ("Stanley", Stanley(a.ke))]:
            lg, e, al, de = run_fixed(cfg, straight_waypoints(offset=off), c, a.v)
            straight[f"{nm}_start{off:+.0f}"] = dict(e_ss=e, alpha=al, delta=de, log_ct=lg["ct"].tolist(), t=lg["t"].tolist())
            print(f"Lurus, offset awal {off:+.0f} m, {nm:7s}: CTE akhir = {e:+.3f} m, delta = {de:+.2f} deg")
    out["straight"] = {k: {kk: vv for kk, vv in v.items() if kk not in ("log_ct", "t")} for k, v in straight.items()}

    # ---------------- 3) plot
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.4))
    curv = np.array([1 / r["R"] for r in rows if r["dir"] == "kiri"])
    Rs = np.array([r["R"] for r in rows if r["dir"] == "kiri"])
    for d, mk in (("kiri", "o-"), ("kanan", "s--")):
        sub = [r for r in rows if r["dir"] == d]
        axs[0].plot(1 / Rs, [r["RL_e_inside"] for r in sub], mk, color=COL["PPO-Lagrangian"], label=f"PPO-L, belok {d}")
        axs[0].plot(1 / Rs, [r["Stanley_e_inside"] for r in sub], mk, color=COL["Stanley"], label=f"Stanley, belok {d}")
    axs[0].plot(curv, [r["e_pp"] for r in rows if r["dir"] == "kiri"], "k:", label="ρ²/2R (α = 0)")
    axs[0].plot(curv, [r["e_rew"] for r in rows if r["dir"] == "kiri"], color="#2a9d4b", lw=2, label="optimum reward")
    axs[0].axhline(0, color="0.5", lw=0.8)
    axs[0].set_xlabel("Kelengkungan 1/R (1/m)"); axs[0].set_ylabel("CTE steady-state ke dalam tikungan (m)")
    axs[0].set_title("Steady-state CTE di lingkaran"); axs[0].legend(fontsize=7.5); axs[0].grid(alpha=0.3)

    for k, v in straight.items():
        nm = "PPO-Lagrangian" if k.startswith("RL") else "Stanley"
        axs[1].plot(v["t"], v["log_ct"], color=COL[nm], ls="-" if "+1" in k else "--", label=k.replace("_", ", "))
    axs[1].axhline(0, color="0.5", lw=0.8); axs[1].set_xlabel("Waktu (s)"); axs[1].set_ylabel("CTE (m)")
    axs[1].set_title("Jalan lurus, offset awal ±1 m"); axs[1].legend(fontsize=7.5); axs[1].grid(alpha=0.3)

    R0 = 50
    e_star, es, tot = reward_optimal_offset(R0, cfg)
    m = (es > -0.5) & (es < 1.2)
    axs[2].plot(es[m], tot[m] - tot.max(), color="#2a9d4b")
    axs[2].axvline(e_star, color="#2a9d4b", ls=":", label=f"optimum reward e = {e_star:.2f} m")
    axs[2].axvline(0.39, color=COL["PPO-Lagrangian"], ls="--", label="PPO-L di path paper e ≈ 0.39 m")
    axs[2].axvline(0, color="k", lw=0.8, label="e = 0")
    axs[2].set_xlabel("Offset ke dalam e (m)"); axs[2].set_ylabel("Reward per langkah − maks")
    axs[2].set_title(f"Lanskap reward steady-state, R = {R0} m"); axs[2].legend(fontsize=7.5); axs[2].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{a.out}/steady_state.png", dpi=150)
    json.dump(out, open(f"{a.out}/steady_state.json", "w"), indent=1)


if __name__ == "__main__":
    main()

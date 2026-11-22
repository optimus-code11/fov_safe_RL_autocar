"""Grid search gain Stanley ke pada path ACAK (distribusi training), bukan path uji.

Kriteria = return episode dengan reward yang sama persis seperti RL (Bagian 7.3 dokumen).
Menghasilkan dua varian:
  ke_best : return tertinggi, FOV diabaikan
  ke_safe : return tertinggi di antara gain dengan pelanggaran FOV paling sedikit
  python tune_stanley.py --preset paper --out results/paper
"""
import argparse
import json
import os

import numpy as np

from config import PRESETS, VEHICLE_FIELDS
from controllers import Stanley
from fov_env import FovPathEnv


def score(cfg, ke, n_ep, seed):
    env = FovPathEnv(cfg)
    ctrl = Stanley(ke)
    rets, viol = [], []
    for i in range(n_ep):
        env.reset(seed=seed + i)
        R, V, done = 0.0, 0, False
        while not done:
            _, r, term, trunc, info = env.step_delta(ctrl(env))
            R += r
            V += int(abs(info["alpha"]) >= env.alpha_max)
            done = term or trunc
        rets.append(R); viol.append(V)
    return float(np.mean(rets)), float(np.mean(viol))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--preset", default="paper")
    p.add_argument("--episodes", type=int, default=40)
    p.add_argument("--rho", type=float, default=None, help="jarak look-ahead [m] (varian F)")
    p.add_argument("--ckpt", default=None, help="ambil parameter fisik (mis. rho) dari cfg_overrides checkpoint")
    p.add_argument("--out", default="results/paper")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    # parameter fisik dari checkpoint (mis. rho) atau --rho; observasi/noise Stanley tetap default
    phys = {}
    if a.ckpt:
        import torch
        ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
        phys = {k: v for k, v in ck.get("cfg_overrides", {}).items() if k in VEHICLE_FIELDS}
    if a.rho is not None:
        phys["rho"] = a.rho
    cfg = PRESETS[a.preset](terminate_on_fov_loss=False, **phys)
    if phys:
        print(f"override fisik: {phys}")
    p_grid = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 22.6834]
    grid = p_grid
    rows = []
    for ke in grid:
        R, V = score(cfg, ke, a.episodes, seed=10_000)
        rows.append(dict(ke=ke, ret=R, viol=V))
        print(f"ke {ke:8.3f}: return {R:8.2f}  pelanggaran FOV/episode {V:6.2f}", flush=True)
    best = max(rows, key=lambda r: r["ret"])
    vmin = min(r["viol"] for r in rows)
    safe = max([r for r in rows if r["viol"] <= vmin + 1e-9], key=lambda r: r["ret"])
    res = dict(grid=rows, ke_best=best["ke"], ke_safe=safe["ke"])
    json.dump(res, open(f"{a.out}/stanley_tuning.json", "w"), indent=1)
    print(f"\nke_best = {best['ke']}  |  ke_safe = {safe['ke']} (pelanggaran {safe['viol']:.2f}/episode)")


if __name__ == "__main__":
    main()

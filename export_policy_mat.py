"""Ekspor bobot actor PPO-Lagrangian ke file .mat untuk simulasi MATLAB (matlab/policy_act.m).

  python export_policy_mat.py --ckpt runs/toy/best.pt   --out matlab/policy_toy.mat
  python export_policy_mat.py --ckpt runs/paper_sym_r2/best.pt --out matlab/policy_paper.mat
"""
import argparse

import numpy as np
import scipy.io
import torch

from config import PRESETS
from fov_env import obs_mirror, obs_version_from_dim


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    sd = ck["model"]
    sym = bool(ck.get("symmetric", False))
    pre = "actor_mean.net." if sym else "actor_mean."
    g = lambda k: sd[pre + k].numpy().astype(np.float64)
    cfg = PRESETS[ck.get("preset", "paper")](**ck.get("cfg_overrides", {}))
    veh = cfg.vehicle
    ov = int(ck.get("obs_version", obs_version_from_dim(ck["obs_dim"])))
    names = ["psi/(pi/4)", "alpha/alpha_bar", "ct/rho", "psi_la/(pi/2)", "delta/delta_max", "a_prev", "v/v_nom"]
    if ov == 2:
        names.append("kappa_la/kappa_max")
    mat = dict(
        W1=g("0.weight"), b1=g("0.bias").reshape(-1, 1),
        W2=g("2.weight"), b2=g("2.bias").reshape(-1, 1),
        W3=g("4.weight"), b3=g("4.bias").reshape(-1, 1),
        symmetric=float(sym),
        mirror=obs_mirror(ov).astype(np.float64).reshape(-1, 1),
        obs_names=np.array(names, dtype=object),
        obs_version=float(ov),
        # parameter saat training -> diperiksa oleh main_compare.m
        train_L=veh.L, train_dt=veh.dt, train_v=veh.v, train_delta_max=veh.delta_max,
        train_rho=veh.rho, train_alpha_max=veh.alpha_max, train_delay_steps=float(veh.delay_steps),
        preset=ck.get("preset", "paper"),
    )
    scipy.io.savemat(a.out, mat)
    print(f"Tersimpan {a.out} (symmetric={sym}, preset={mat['preset']}, obs_version={ov})")


if __name__ == "__main__":
    main()

"""Ekspor checkpoint PPO-L (preset car, obs_version 3) ke .npz untuk deploy/rl_steer.py (numpy saja).

  python tools/export_policy_npz.py --ckpt runs/car_v2abs_s1/best.pt --out deploy/models/policy_car.npz
Juga menyalin lane_obs.py ke deploy/ agar observasi di Pi dibentuk oleh kode yang identik.
"""
import argparse
import os
import shutil
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def export(ckpt, out):
    from config import PRESETS
    from controllers import RLPolicy
    pol = RLPolicy(ckpt)
    if pol.obs_version != 3:
        raise SystemExit(f"Checkpoint obs_version {pol.obs_version}; deploy Pi butuh obs_version 3 (preset car_train)")
    net = pol.agent.actor_mean.net if hasattr(pol.agent.actor_mean, "net") else pol.agent.actor_mean
    lin = [m for m in net if isinstance(m, torch.nn.Linear)]
    assert len(lin) == 3
    cfg = PRESETS[pol.preset](**{k: v for k, v in pol.cfg_overrides.items()})
    mirror = getattr(pol.agent.actor_mean, "mirror", torch.ones(pol.obs_dim)).numpy()
    data = {f"W{i}": l.weight.detach().numpy().astype(np.float32) for i, l in enumerate(lin)}
    data.update({f"b{i}": l.bias.detach().numpy().astype(np.float32) for i, l in enumerate(lin)})
    data.update(symmetric=np.array(pol.agent.actor_mean.__class__.__name__ == "SymmetricMean"),
                mirror=mirror.astype(np.float32), obs_version=np.array(3), delta_max=np.array(cfg.vehicle.delta_max),
                rho=np.array(cfg.vehicle.rho), alpha_bar=np.array(np.deg2rad(cfg.car.alpha_bar_cost_deg)),
                source=np.array(os.path.abspath(ckpt)))
    if pol.act_filter_beta:                     # hanya bila dipakai saat training -> ekspor lama tidak berubah
        data["act_filter_beta"] = np.array(pol.act_filter_beta)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    np.savez(out, **data)
    dst = os.path.join(ROOT, "deploy", "lane_obs.py")
    shutil.copyfile(os.path.join(ROOT, "lane_obs.py"), dst)
    print(f"-> {out}  (symmetric={bool(data['symmetric'])}, delta_max={np.degrees(cfg.vehicle.delta_max):.1f} deg)")
    print(f"-> {dst} (salinan lane_obs.py)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default=os.path.join(ROOT, "deploy", "models", "policy_car.npz"))
    a = ap.parse_args()
    export(a.ckpt, a.out)

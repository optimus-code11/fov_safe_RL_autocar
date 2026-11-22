"""Evaluasi Stanley vs PPO-Lagrangian pada path paper + plot ala skrip MATLAB.

  python evaluate.py --ckpt runs/paper/best.pt --preset paper --out results/paper
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

from config import PRESETS, PAPER_WAYPOINTS, VEHICLE_FIELDS
from controllers import RLPolicy, Stanley, run_episode
from fov_env import FovPathEnv

COL = {"Stanley": "#1f6fd1", "PPO-Lagrangian": "#d6372b"}


EVAL_FORCED = ("terminate_on_fov_loss", "blind_when_out_of_fov")   # selalu ditentukan oleh evaluasi, bukan checkpoint


def eval_cfg(preset, noise, blind=False, overrides=None):
    """Config evaluasi. overrides = cfg_overrides dari checkpoint (obs_version, err_norm, rho, ...);
    terminate_on_fov_loss selalu False dan blind/noise ditentukan oleh argumen."""
    kw = {k: v for k, v in (overrides or {}).items() if k not in EVAL_FORCED}
    kw.update(terminate_on_fov_loss=False)       # seperti simulasi paper: tidak berhenti saat FOV hilang
    if not noise:
        kw.update(obs_noise_alpha_deg=0, obs_noise_psi_deg=0, obs_noise_ct_frac=0, obs_noise_kappa_frac=0)
    if blind:
        kw.update(blind_when_out_of_fov=True)    # pengukuran ditahan saat garis di luar FOV (adil untuk Stanley)
    return PRESETS[preset](**kw)


def physical_overrides(overrides):
    """Hanya override parameter fisik kendaraan (mis. rho): dipakai untuk env Stanley, supaya Stanley
    dievaluasi di kendaraan yang sama tetapi dengan observasi/RNG default (tidak terpengaruh obs_version)."""
    return {k: v for k, v in (overrides or {}).items() if k in VEHICLE_FIELDS}


def path_radius(path):
    """Jari-jari kelengkungan |R| path di setiap sampel (dari d(heading)/ds, dihaluskan sedikit)."""
    dh = np.diff(np.unwrap(path.heading))
    ds = np.maximum(np.diff(path.s), 1e-9)
    k = np.convolve(np.append(dh / ds, dh[-1] / ds[-1]), np.ones(5) / 5, mode="same")
    return 1.0 / np.maximum(np.abs(k), 1e-9)


def sharp_mask(path, r_sharp, window):
    """True di sampel path yang berjarak <= window (panjang busur) dari bagian dengan R_path < r_sharp."""
    core = path_radius(path) < r_sharp
    if not core.any():
        return core
    s = path.s
    s_core = s[core]
    j = np.clip(np.searchsorted(s_core, s), 1, len(s_core) - 1)
    dist = np.minimum(np.abs(s - s_core[j - 1]), np.abs(s - s_core[j]))
    return dist <= window


def metrics(lg, amax, path=None, r_sharp=None, e_max=None, sharp_window=0.0):
    a = np.abs(lg["alpha"])
    rms = lambda x: float(np.sqrt(np.mean(x ** 2))) if len(x) else float("nan")
    out = dict(rms_ct=rms(lg["ct"]),
               max_abs_ct=float(np.max(np.abs(lg["ct"]))),
               rms_psi_deg=float(np.rad2deg(np.sqrt(np.mean(lg["psi"] ** 2)))),
               max_alpha_deg=float(np.rad2deg(a.max())),
               fov_violation_steps=int((a >= amax).sum()),
               rms_ddelta_deg=float(np.rad2deg(np.sqrt(np.mean(np.diff(lg["delta"]) ** 2)))),
               time_s=float(lg["t"][-1]), reached=bool(lg["reached"]))
    if path is not None and r_sharp is not None:     # CTE dekat tikungan tajam (R_path < R kritis FOV, +-window) vs lain
        idx = np.clip(np.searchsorted(path.s, lg["s"]), 0, path.n - 1)
        sharp = sharp_mask(path, r_sharp, sharp_window)[idx]
        out.update(rms_ct_sharp=rms(lg["ct"][sharp]), rms_ct_other=rms(lg["ct"][~sharp]),
                   frac_time_sharp=float(sharp.mean()))
    if e_max is not None:
        out["ct_exceed_steps"] = int((np.abs(lg["ct"]) >= e_max).sum())
    return out


def draw_vehicle(ax, x, y, th, L, col):
    W = 0.45 * L
    shape = np.array([[0, W / 2], [0, -W / 2], [-L, -W / 2], [-L, W / 2]])
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    pts = shape @ R.T + [x, y]
    ax.add_patch(Polygon(pts, closed=True, fc=col, alpha=0.4, ec="k", lw=0.6))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="runs/paper/best.pt")
    p.add_argument("--preset", default="paper")
    p.add_argument("--ke", type=float, default=22.6834)
    p.add_argument("--v", type=float, default=None, help="kecepatan uji (default: v nominal preset)")
    p.add_argument("--noise", action="store_true", help="pakai noise sensor saat evaluasi")
    p.add_argument("--blind", action="store_true",
                   help="mode buta: pengukuran ditahan di nilai valid terakhir saat |alpha| >= alpha_bar")
    p.add_argument("--e-max", type=float, default=None,
                   help="ambang CTE untuk metrik ct_exceed_steps (default: e_max checkpoint, bila ada)")
    p.add_argument("--out", default="results/paper")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    rl = RLPolicy(a.ckpt)
    cfg = eval_cfg(a.preset, a.noise, a.blind, rl.cfg_overrides)                        # env policy (sesuai checkpoint)
    cfgs = {"Stanley": eval_cfg(a.preset, a.noise, a.blind, physical_overrides(rl.cfg_overrides)),
            "PPO-Lagrangian": cfg}
    veh = cfg.vehicle
    amax = veh.alpha_max
    v = a.v or veh.v
    ctrls = {"Stanley": Stanley(a.ke), "PPO-Lagrangian": rl}
    e_max = a.e_max if a.e_max is not None else rl.args.get("e_max")
    r_sharp = veh.rho / (2 * np.sin(amax))           # R kritis FOV
    _env = FovPathEnv(cfg, eval_mode=True); _env.reset(seed=0)
    mkw = dict(path=_env.path, r_sharp=r_sharp, e_max=e_max, sharp_window=veh.rho)   # "dekat" = +-rho
    logs = {n: run_episode(FovPathEnv(cfgs[n], eval_mode=True, v_override=v), c, seed=0) for n, c in ctrls.items()}
    res = {n: metrics(lg, amax, **mkw) for n, lg in logs.items()}

    # ---------------- Figure: perbandingan data (ala MATLAB figure 2)
    fig, axs = plt.subplots(5, 1, figsize=(8, 11), sharex=True)
    items = [("ct", 1, "Cross-track (m)"), ("psi", 180 / np.pi, r"$\psi_{err}$ (deg)"),
             ("alpha", 180 / np.pi, r"$\alpha$ (deg)"), ("delta", 180 / np.pi, r"$\delta$ (deg)"),
             ("h", 1, r"$h=\sin^2\bar\alpha-\sin^2\alpha$")]
    for ax, (k, sc, lab) in zip(axs, items):
        for n, lg in logs.items():
            ax.plot(lg["t"], lg[k] * sc, color=COL[n], lw=1.5, label=n)
        ax.set_ylabel(lab); ax.grid(alpha=0.3)
    for s in (1, -1):
        axs[2].axhline(s * np.rad2deg(amax), color="k", ls="--", lw=1)
        axs[3].axhline(s * np.rad2deg(veh.delta_max), color="k", ls=":", lw=1)
    axs[4].axhline(0, color="k", lw=1)
    axs[0].legend(); axs[0].set_title(f"Stanley vs PPO-Lagrangian (v = {v:.1f} m/s)")
    axs[-1].set_xlabel("Waktu (s)")
    fig.tight_layout(); fig.savefig(f"{a.out}/comparison.png", dpi=150); fig.savefig(f"{a.out}/comparison.svg")

    # ---------------- Figure: trajectori + snapshot FOV (ala MATLAB figure 3)
    env = FovPathEnv(cfg, eval_mode=True); env.reset(seed=0)
    path, wp = env.path, PAPER_WAYPOINTS * veh.path_scale
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(path.xy[:, 0], path.xy[:, 1], "k--", lw=1)
    ax.plot(wp[:, 0], wp[:, 1], "ko", ms=5, label="Waypoints")
    dlen = 2 * veh.rho
    for n, lg in logs.items():
        c = COL[n]
        ax.plot(lg["x"], lg["y"], color=c, lw=1.3, label=n)
        for w in wp:
            k = int(np.argmin(np.hypot(lg["x"] - w[0], lg["y"] - w[1])))
            x, y, th = lg["x"][k], lg["y"][k], lg["theta"][k]
            draw_vehicle(ax, x, y, th, veh.L, c)
            ang = np.linspace(th - amax, th + amax, 20)
            ax.add_patch(Polygon(np.vstack([[x, y], np.c_[x + dlen * np.cos(ang), y + dlen * np.sin(ang)]]),
                                 fc=c, alpha=0.1, ec=c, ls=":"))
    ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.legend(); ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
    ax.set_title("Trajektori dan FOV di setiap waypoint")
    fig.tight_layout(); fig.savefig(f"{a.out}/snapshots.png", dpi=150); fig.savefig(f"{a.out}/snapshots.svg")

    # ---------------- Figure: phase portrait (ala MATLAB figure 4)
    fig, ax = plt.subplots(figsize=(7, 5))
    for n, lg in logs.items():
        ax.plot(lg["ct"], np.rad2deg(lg["alpha"]), color=COL[n], lw=1.3, label=n)
        ax.plot(lg["ct"][0], np.rad2deg(lg["alpha"][0]), "o", color=COL[n])
        ax.plot(lg["ct"][-1], np.rad2deg(lg["alpha"][-1]), "x", color=COL[n], ms=9, mew=2)
    for s in (1, -1):
        ax.axhline(s * np.rad2deg(amax), color="k", ls="--", lw=1)
    ax.set_xlabel(r"Cross-track error $e_{ct}$ (m)"); ax.set_ylabel(r"$\alpha$ (deg)")
    ax.set_title(r"Phase portrait: $\alpha$ vs cross-track"); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(f"{a.out}/phase.png", dpi=150)

    # ---------------- Speed sweep: pelanggaran FOV vs kecepatan
    speeds = np.round(np.linspace(0.5, 2.0, 13) * veh.v, 3)
    sweep = {n: [] for n in ctrls}
    for vs in speeds:
        for n, c in ctrls.items():
            lg = run_episode(FovPathEnv(cfgs[n], eval_mode=True, v_override=float(vs)), c, seed=0)
            sweep[n].append(metrics(lg, amax, **mkw))
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    for n in ctrls:
        axs[0].plot(speeds, [m["max_alpha_deg"] for m in sweep[n]], "o-", color=COL[n], label=n)
        axs[1].plot(speeds, [m["fov_violation_steps"] for m in sweep[n]], "o-", color=COL[n], label=n)
        axs[2].plot(speeds, [m["rms_ct"] for m in sweep[n]], "o-", color=COL[n], label=n)
    axs[0].axhline(np.rad2deg(amax), color="k", ls="--", lw=1)
    lo, hi = cfg.v_range
    for ax, t in zip(axs, ["max |α| (deg)", "Langkah dengan |α| ≥ ᾱ", "RMS cross-track (m)"]):
        ax.axvspan(lo * veh.v, hi * veh.v, color="0.85", zorder=0, label="rentang v saat training")
        ax.set_title(t); ax.set_xlabel("v (m/s)"); ax.grid(alpha=0.3)
    axs[0].legend()
    fig.tight_layout(); fig.savefig(f"{a.out}/speed_sweep.png", dpi=150)

    # ---------------- kurva training
    hist_path = os.path.join(os.path.dirname(a.ckpt), "history.json")
    if os.path.exists(hist_path):
        h = json.load(open(hist_path))
        st = [r["steps"] for r in h]
        has_e = "lam_e" in h[0]
        nan = lambda x: x if x is not None else np.nan
        fig, axs = plt.subplots(1, 5 if has_e else 3, figsize=(22 if has_e else 14, 3.6))
        args = ctrls["PPO-Lagrangian"].args
        axs[0].plot(st, [r["ep_return"] for r in h]); axs[0].set_title("Return per episode")
        axs[1].plot(st, [nan(r["ep_cost"]) for r in h])
        axs[1].axhline(args.get("cost_limit", 1.0), color="k", ls="--", lw=1, label="cost limit d")
        axs[1].set_title("Cost per episode J_C"); axs[1].legend()
        axs[2].plot(st, [r["lam"] for r in h]); axs[2].set_title("Multiplier λ")
        if has_e:
            axs[3].plot(st, [nan(r["ep_cost_e"]) for r in h])
            axs[3].axhline(args.get("cost_limit_e"), color="k", ls="--", lw=1, label="cost limit d_e")
            axs[3].set_title(f"Cost CTE per episode J_E (|ct| ≥ {args.get('e_max')} m)"); axs[3].legend()
            axs[4].plot(st, [r["lam_e"] for r in h]); axs[4].set_title("Multiplier λ_e")
        for ax in axs:
            ax.set_xlabel("Langkah environment"); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(f"{a.out}/training.png", dpi=150)

    json.dump(dict(v=v, blind=a.blind, noise=a.noise, r_sharp=r_sharp, e_max=e_max, nominal=res, sweep={n: dict(zip(map(float, speeds), m)) for n, m in sweep.items()}),
              open(f"{a.out}/metrics.json", "w"), indent=1)
    print(f"\nPath paper, v = {v} m/s, alpha_bar = {np.rad2deg(amax):.1f} deg, blind = {a.blind}, "
          f"noise = {a.noise}, R_sharp = {r_sharp:.3f} m")
    print(f"{'Metrik':22s}" + "".join(f"{n:>16s}" for n in ctrls))
    for k in res["Stanley"]:
        print(f"{k:22s}" + "".join(f"{str(round(res[n][k], 3)) if not isinstance(res[n][k], bool) else str(res[n][k]):>16s}" for n in ctrls))
    print("\nSpeed sweep (langkah pelanggaran FOV):")
    for i, vs in enumerate(speeds):
        print(f"  v={vs:6.2f}: " + "  ".join(f"{n}={sweep[n][i]['fov_violation_steps']:3d} (max|a| {sweep[n][i]['max_alpha_deg']:5.1f})" for n in ctrls))


if __name__ == "__main__":
    main()

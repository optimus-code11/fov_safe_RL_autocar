"""Animasi Stanley vs PPO-Lagrangian di lintasan paper -> video MP4 (atau GIF).

  python animate.py --ckpt runs/paper/best.pt --ke 12 --out results/paper/animation.mp4
  python animate.py --ckpt runs/paper/best.pt --ke 12 --follow --out results/paper/animation_follow.mp4
  python animate.py --ckpt runs/paper/best.pt --ke 12 --v 15 --out results/paper/animation_v15.mp4
  python animate.py ... --only PPO-Lagrangian          # satu kontroler saja
  python animate.py ... --out anim.gif                  # GIF (tanpa ffmpeg)

Di video: wedge FOV kamera, garis ke look-ahead point (titik di jarak rho pada path), jejak,
waypoint yang sudah dilewati, dan grafik alpha(t) & cross-track(t) yang berjalan.
Saat |alpha| >= alpha_bar, wedge kontroler itu berkedip merah dan label "FOV LOST" muncul.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from matplotlib.patches import Polygon

from config import PAPER_WAYPOINTS
from controllers import RLPolicy, Stanley, run_episode
from evaluate import COL, eval_cfg, physical_overrides
from fov_env import FovPathEnv


def vehicle_poly(x, y, th, L):
    W = 0.45 * L
    shape = np.array([[0, W / 2], [0, -W / 2], [-L, -W / 2], [-L, W / 2]])
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return shape @ R.T + [x, y]


def fov_poly(x, y, th, amax, dlen):
    ang = np.linspace(th - amax, th + amax, 24)
    return np.vstack([[x, y], np.c_[x + dlen * np.cos(ang), y + dlen * np.sin(ang)]])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="runs/paper/best.pt")
    p.add_argument("--preset", default="paper")
    p.add_argument("--ke", type=float, default=12.0)
    p.add_argument("--v", type=float, default=None)
    p.add_argument("--noise", action="store_true")
    p.add_argument("--blind", action="store_true", help="pengukuran ditahan saat garis di luar FOV")
    p.add_argument("--only", default=None, choices=["Stanley", "PPO-Lagrangian"])
    p.add_argument("--follow", action="store_true", help="kamera mengikuti kendaraan (zoom)")
    p.add_argument("--zoom", type=float, default=None, help="setengah tinggi jendela follow [m] (default 2*rho)")
    p.add_argument("--speed", type=float, default=1.0, help="kecepatan putar video (1 = real-time)")
    p.add_argument("--dpi", type=int, default=120)
    p.add_argument("--out", default="results/paper/animation.mp4")
    a = p.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    rl = RLPolicy(a.ckpt)
    cfg = eval_cfg(a.preset, a.noise, a.blind, rl.cfg_overrides)          # env policy (sesuai checkpoint)
    cfgs = {"Stanley": eval_cfg(a.preset, a.noise, a.blind, physical_overrides(rl.cfg_overrides)),
            "PPO-Lagrangian": cfg}
    veh = cfg.vehicle
    amax, L = veh.alpha_max, veh.L
    v = a.v or veh.v
    ctrls = {"Stanley": Stanley(a.ke), "PPO-Lagrangian": rl}
    if a.only:
        ctrls = {a.only: ctrls[a.only]}
    logs = {n: run_episode(FovPathEnv(cfgs[n], eval_mode=True, v_override=v), c, seed=0) for n, c in ctrls.items()}
    n_frames = max(len(lg["t"]) for lg in logs.values())
    dt = veh.dt

    env = FovPathEnv(cfg, eval_mode=True); env.reset(seed=0)
    path, wp = env.path.xy, PAPER_WAYPOINTS * veh.path_scale
    dlen = 2 * veh.rho

    # ------------------------------------------------------------ layout
    fig = plt.figure(figsize=(12, 8))
    gs = fig.add_gridspec(3, 2, height_ratios=[2.6, 1, 1], hspace=0.45, wspace=0.18)
    ax = fig.add_subplot(gs[0, :])
    axa = fig.add_subplot(gs[1, :])
    axc = fig.add_subplot(gs[2, :], sharex=axa)

    ax.plot(path[:, 0], path[:, 1], "k--", lw=1, label="Reference path")
    wp_dots = ax.scatter(wp[:, 0], wp[:, 1], s=40, c="white", edgecolors="k", zorder=5, label="Waypoints")
    for i, w in enumerate(wp):
        ax.annotate(f"WP{i}", w, textcoords="offset points", xytext=(5, 6), fontsize=8)
    ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
    pad = 3 * veh.rho
    full_lim = (path[:, 0].min() - pad, path[:, 0].max() + pad, path[:, 1].min() - pad, path[:, 1].max() + pad)
    ax.set_xlim(full_lim[:2]); ax.set_ylim(full_lim[2:])

    T_end = (n_frames - 1) * dt
    for axx, lab in [(axa, r"$\alpha$ (deg)"), (axc, "Cross-track (m)")]:
        axx.set_xlim(0, T_end); axx.grid(alpha=0.3); axx.set_ylabel(lab)
    amax_deg = np.rad2deg(amax)
    for s in (1, -1):
        axa.axhline(s * amax_deg, color="k", ls="--", lw=1)
    axa.axhspan(amax_deg, 95, color="#d6372b", alpha=0.07); axa.axhspan(-95, -amax_deg, color="#d6372b", alpha=0.07)
    amx = max(np.rad2deg(np.abs(lg["alpha"])).max() for lg in logs.values())
    axa.set_ylim(-max(amx, amax_deg) * 1.15, max(amx, amax_deg) * 1.15)
    cmx = max(np.abs(lg["ct"]).max() for lg in logs.values())
    axc.set_ylim(-cmx * 1.2, cmx * 1.2); axc.set_xlabel("Waktu (s)")

    art = {}
    for n, lg in logs.items():
        c = COL[n]
        d = {}
        d["trail"], = ax.plot([], [], color=c, lw=1.6, label=n)
        d["fov"] = ax.add_patch(Polygon(fov_poly(0, 0, 0, amax, dlen), closed=True, fc=c, alpha=0.15, ec=c, ls=":"))
        d["car"] = ax.add_patch(Polygon(vehicle_poly(0, 0, 0, L), closed=True, fc=c, alpha=0.7, ec="k", lw=0.8))
        d["los"], = ax.plot([], [], color=c, lw=1.2)
        d["la"], = ax.plot([], [], "o", color=c, ms=6, mec="k")
        d["a_line"], = axa.plot([], [], color=c, lw=1.5, label=n)
        d["c_line"], = axc.plot([], [], color=c, lw=1.5)
        art[n] = d
    ax.legend(loc="lower left", fontsize=8, ncol=2)
    axa.legend(loc="upper right", fontsize=8, ncol=2)
    cur_a = axa.axvline(0, color="0.4", lw=0.8); cur_c = axc.axvline(0, color="0.4", lw=0.8)
    title = ax.set_title("")
    status = ax.text(0.01, 0.98, "", transform=ax.transAxes, ha="left", va="top", fontsize=8.5, family="monospace",
                     multialignment="left", zorder=10,
                     bbox=dict(fc="white", ec="0.7", alpha=0.85))
    passed = np.zeros(len(wp), bool)

    def update(f):
        lines, xs, ys = [], [], []
        for n, lg in logs.items():
            k = min(f, len(lg["t"]) - 1)
            x, y, th, al = lg["x"][k], lg["y"][k], lg["theta"][k], lg["alpha"][k]
            d = art[n]
            lost = abs(al) >= amax
            d["trail"].set_data(lg["x"][:k + 1], lg["y"][:k + 1])
            d["car"].set_xy(vehicle_poly(x, y, th, L))
            d["fov"].set_xy(fov_poly(x, y, th, amax, dlen))
            blink = lost and (f // 3) % 2 == 0
            d["fov"].set_facecolor("#ff0000" if blink else COL[n]); d["fov"].set_alpha(0.35 if lost else 0.15)
            lp = lg["rho_pt"][k]
            d["los"].set_data([x, lp[0]], [y, lp[1]]); d["los"].set_linestyle("--" if lost else "-")
            d["la"].set_data([lp[0]], [lp[1]])
            d["a_line"].set_data(lg["t"][:k + 1], np.rad2deg(lg["alpha"][:k + 1]))
            d["c_line"].set_data(lg["t"][:k + 1], lg["ct"][:k + 1])
            n_viol = int((np.abs(lg["alpha"][:k + 1]) >= amax).sum())
            flag = "  FOV LOST" if lost else ("  selesai" if f >= len(lg["t"]) - 1 else "")
            lines.append(f"{n:15s} α={np.rad2deg(al):6.1f}°  e={lg['ct'][k]:5.2f} m  "
                         f"δ={np.rad2deg(lg['delta'][k]):5.1f}°  langgar={n_viol:3d}{flag}")
            passed[:] |= np.hypot(wp[:, 0] - x, wp[:, 1] - y) < 1.5 * veh.L
            xs.append(x); ys.append(y)
        wp_dots.set_facecolors(np.where(passed[:, None], [[0.2, 0.7, 0.3, 1]], [[1, 1, 1, 1]]))
        t = f * dt
        cur_a.set_xdata([t, t]); cur_c.set_xdata([t, t])
        status.set_text("\n".join(lines))
        title.set_text(f"t = {t:5.2f} s   |   v = {v:.1f} m/s   |   FOV ±{amax_deg:.0f}°   |   ρ = {veh.rho} m")
        if a.follow:
            h = a.zoom or 2 * veh.rho
            cx, cy = np.mean(xs), np.mean(ys)
            h = max(h, (max(xs) - min(xs)) / 2 + veh.rho, (max(ys) - min(ys)) / 2 + veh.rho)
            ratio = (full_lim[1] - full_lim[0]) / (full_lim[3] - full_lim[2])   # sama dgn tampilan penuh
            ax.set_xlim(cx - ratio * h, cx + ratio * h); ax.set_ylim(cy - h, cy + h)
        return []

    fps = max(1, round(a.speed / dt))
    hold = int(1.5 * fps)                                  # tahan frame terakhir 1.5 s
    frames = list(range(n_frames)) + [n_frames - 1] * hold
    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    if a.out.lower().endswith(".gif"):
        writer = PillowWriter(fps=fps)
    else:
        writer = FFMpegWriter(fps=fps, bitrate=3000, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])
    anim.save(a.out, writer=writer, dpi=a.dpi)
    print(f"Tersimpan: {a.out}  ({len(frames)} frame, {fps} fps, {len(frames) / fps:.1f} s)")


if __name__ == "__main__":
    main()

"""Animasi Stanley (setelan mobil) vs PPO-Lagrangian di lintasan NYATA (preset car) -> MP4 (OpenCV) atau GIF.

  python animate_car.py                                   # v_real 0.11 m/s, dengan noise -> results/car/animation_car.mp4
  python animate_car.py --v 0.30 --out results/car/animation_car_v030.mp4
  python animate_car.py --no-noise --out results/car/animation_car_nonoise.mp4
  python animate_car.py --out results/car/animation_car.gif

Panel: (atas) lintasan nyata penuh + jejak kedua mobil; (bawah kiri/tengah) kamera ikut tiap mobil dengan area
pandang kamera SEBENARNYA (visible(X, Y) dari bev.yaml + K, D) dan stiker yang terlihat; (kanan) CTE terukur dan
sudut setir terkirim terhadap waktu, dengan log Stanley mobil asli (abu-abu) sebagai acuan.
Saat lock hilang, area pandang kontroler itu berkedip merah.
"""
import argparse
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

from car_env import PiStanley, run_car_episode  # noqa: E402
from config import PRESETS  # noqa: E402
from controllers import RLPolicy  # noqa: E402
from evaluate_car import NO_NOISE, kak  # noqa: E402
from validate_car import real_data, real_track_env  # noqa: E402

COL = {"Stanley k=1.0": "#1f6fd1", "PPO-L": "#d6372b"}


def vehicle_poly(x, y, th, L=0.135, W=0.12, front_overhang=0.05, rear_overhang=0.04):
    """Badan mobil; (x, y) = tengah poros depan."""
    shape = np.array([[front_overhang, W / 2], [front_overhang, -W / 2], [-L - rear_overhang, -W / 2],
                      [-L - rear_overhang, W / 2]])
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    return shape @ R.T + [x, y]


def visible_outline(cam):
    """Batas area pandang (frame kendaraan) dari tabel visibilitas kamera."""
    import cv2
    cam.visible(0.5, 0.0)
    m = cam._vis.astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cnts, key=cv2.contourArea).reshape(-1, 2)          # (kolom j = Y, baris i = X)
    X = cam.x_min + c[:, 1] * cam._res
    Y = -cam.y_half + c[:, 0] * cam._res
    return np.c_[X, Y]


def to_world(pts, x, y, th):
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    return pts @ R.T + [x, y]


def dash_rects(env):
    """Persegi panjang stiker (dunia) dan pusatnya."""
    L, W = env.cfg.car.dash_length, 0.015
    out = []
    for (cx, cy), h in zip(env.dash_xy, env.dash_hd):
        u = np.array([math.cos(h), math.sin(h)])
        n = np.array([-u[1], u[0]])
        out.append(np.array([[cx, cy] + a * u * L / 2 + b * n * W / 2 for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))]))
    return out


def run(name, v, noise, seed, ckpt):
    if name.startswith("PPO"):
        cfg = PRESETS["car_train"](**({} if noise else NO_NOISE))
        ctl = RLPolicy(ckpt)
    else:
        cfg = PRESETS["car"](**({} if noise else NO_NOISE))
        ctl = PiStanley(k=1.0)
    env = real_track_env(cfg, v_override=v)
    lg = run_car_episode(env, ctl, seed=seed)
    return env, lg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/car_v2abs_s2/best.pt")
    ap.add_argument("--v", type=float, default=0.11, help="kecepatan fisik tunak [m/s]")
    ap.add_argument("--no-noise", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--speed", type=float, default=1.0, help="kecepatan putar (1 = real-time)")
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--dpi", type=int, default=100)
    ap.add_argument("--out", default="results/car/animation_car.mp4")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    noise = not a.no_noise

    runs = {n: run(n, a.v, noise, a.seed, a.ckpt) for n in COL}
    mets = {n: kak(lg) for n, (env, lg) in runs.items()}
    env0 = runs["Stanley k=1.0"][0]
    cam = env0.cam
    outline = visible_outline(cam)
    rects = dash_rects(env0)
    path = env0.path
    real = real_data()
    t_real = real["t"]

    T = max(lg["t"][-1] for _, lg in runs.values())
    dt_frame = a.speed / a.fps
    times = np.arange(0, T + dt_frame, dt_frame)

    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.15], height_ratios=[1, 1.15], hspace=0.28, wspace=0.22)
    ax_map = fig.add_subplot(gs[0, :2])
    ax_f = {n: fig.add_subplot(gs[1, i]) for i, n in enumerate(COL)}
    ax_cte = fig.add_subplot(gs[0, 2])
    ax_d = fig.add_subplot(gs[1, 2])

    # --- peta penuh
    ax_map.plot(path.xy[:, 0], path.xy[:, 1], color="0.75", lw=1, ls="--", zorder=1)
    for r in rects:
        ax_map.add_patch(Polygon(r, closed=True, fc="#f2c200", ec="0.3", lw=0.3, zorder=2))
    ax_map.set_aspect("equal")
    ax_map.set_xlim(path.xy[:, 0].min() - 0.15, path.xy[:, 0].max() + 0.15)
    ax_map.set_ylim(path.xy[:, 1].min() - 0.25, path.xy[:, 1].max() + 0.25)
    ax_map.grid(alpha=0.25)
    ax_map.set_xlabel("x [m]"); ax_map.set_ylabel("y [m]")
    ax_map.set_title(f"Lintasan nyata (sim preset car), v_real = {a.v:.2f} m/s, {'dengan' if noise else 'tanpa'} noise")

    art = {}
    for n, (env, lg) in runs.items():
        c = COL[n]
        art[n] = dict(
            trail=ax_map.plot([], [], color=c, lw=1.6, zorder=4, label=n)[0],
            body=ax_map.add_patch(Polygon(vehicle_poly(0, 0, 0), closed=True, fc=c, ec="k", lw=0.6, alpha=0.85, zorder=5)),
            fov=ax_map.add_patch(Polygon(outline, closed=True, fc=c, ec=c, alpha=0.12, lw=0.8, zorder=3)),
        )
        # panel ikut
        af = ax_f[n]
        af.plot(path.xy[:, 0], path.xy[:, 1], color="0.7", lw=1, ls="--", zorder=1)
        dash_p = [af.add_patch(Polygon(r, closed=True, fc="#f2c200", ec="0.3", lw=0.4, zorder=2)) for r in rects]
        art[n].update(
            dash_p=dash_p,
            f_fov=af.add_patch(Polygon(outline, closed=True, fc=c, ec=c, alpha=0.15, lw=1.2, zorder=3)),
            f_body=af.add_patch(Polygon(vehicle_poly(0, 0, 0), closed=True, fc=c, ec="k", lw=0.8, alpha=0.9, zorder=5)),
            f_trail=af.plot([], [], color=c, lw=1.5, zorder=4)[0],
            f_wheel=af.plot([], [], color="k", lw=2.5, zorder=6)[0],
            f_txt=af.text(0.02, 0.98, "", transform=af.transAxes, va="top", ha="left", fontsize=9, family="monospace",
                          bbox=dict(fc="white", ec="0.7", alpha=0.85)),
        )
        af.set_aspect("equal"); af.grid(alpha=0.25)
        m = mets[n]
        af.set_title(f"{n}: RMS CTE {m['cte_rms_cm']:.2f} cm, δ maks {m['steer_maks_deg']:.1f}°, "
                     f"osc {m['osc_amp_deg_>1Hz']:.2f}°", fontsize=10, color=c)
    ax_map.legend(loc="upper left", fontsize=9)

    # --- grafik waktu
    ax_cte.plot(t_real, real["cte"] * 100, color="0.6", lw=0.8, label="mobil asli Stanley k=1 (log, v≈0.11)")
    ax_d.plot(t_real, np.degrees(real["delta"]), color="0.6", lw=0.8)
    for n, (env, lg) in runs.items():
        ax_cte.plot(lg["t"], lg["cte_meas"] * 100, color=COL[n], lw=0.6, alpha=0.25)
        ax_d.plot(lg["t"], np.degrees(lg["delta_sent"]), color=COL[n], lw=0.6, alpha=0.25)
        art[n]["cte_line"] = ax_cte.plot([], [], color=COL[n], lw=1.3, label=n)[0]
        art[n]["d_line"] = ax_d.plot([], [], color=COL[n], lw=1.3)[0]
    ax_cte.axhspan(-5, 5, color="green", alpha=0.07, label="KAK |CTE| ≤ 5 cm (RMS)")
    ax_cte.set_ylabel("CTE terukur [cm]"); ax_cte.grid(alpha=0.3); ax_cte.legend(fontsize=8, loc="lower left")
    ax_d.set_ylabel("δ terkirim [deg]"); ax_d.set_xlabel("waktu [s]"); ax_d.grid(alpha=0.3)
    for s_ in (1, -1):
        ax_d.axhline(s_ * 25, color="k", ls=":", lw=0.8)
    for ax_ in (ax_cte, ax_d):
        ax_.set_xlim(0, T)
    cur = [ax_.axvline(0, color="k", lw=0.8) for ax_ in (ax_cte, ax_d)]
    title = fig.suptitle("", fontsize=12)
    half = 0.55

    def frame(tf):
        for n, (env, lg) in runs.items():
            k = int(min(np.searchsorted(lg["t"], tf, side="right") - 1, len(lg["t"]) - 1))
            k = max(k, 0)
            x, y, th = lg["x"][k], lg["y"][k], lg["theta"][k]
            A = art[n]
            lost = lg["has_lock"][k] < 1
            fov_w = to_world(outline, x, y, th)
            for key in ("fov", "f_fov"):
                A[key].set_xy(fov_w)
                A[key].set_facecolor("red" if lost else COL[n])
                A[key].set_alpha(0.35 if lost else (0.12 if key == "fov" else 0.15))
            vp = vehicle_poly(x, y, th)
            A["body"].set_xy(vp); A["f_body"].set_xy(vp)
            A["trail"].set_data(lg["x"][:k + 1], lg["y"][:k + 1])
            A["f_trail"].set_data(lg["x"][:k + 1], lg["y"][:k + 1])
            # roda depan (sudut fisik)
            dph = lg["delta_phys"][k]
            u = np.array([math.cos(th + dph), math.sin(th + dph)]) * 0.03
            A["f_wheel"].set_data([x - u[0], x + u[0]], [y - u[1], y + u[1]])
            # stiker terlihat
            rel = env.dash_xy - [x, y]
            cX = math.cos(th) * rel[:, 0] + math.sin(th) * rel[:, 1]
            cY = -math.sin(th) * rel[:, 0] + math.cos(th) * rel[:, 1]
            vis = cam.visible(cX, cY)
            for p_, vv in zip(A["dash_p"], vis):
                p_.set_facecolor("#ffd400" if vv else "#d9cfa0")
                p_.set_edgecolor("k" if vv else "0.6")
                p_.set_linewidth(1.0 if vv else 0.3)
            af = ax_f[n]
            af.set_xlim(x - half + 0.25 * math.cos(th), x + half + 0.25 * math.cos(th))
            af.set_ylim(y - half * 0.8 + 0.25 * math.sin(th), y + half * 0.8 + 0.25 * math.sin(th))
            done = k == len(lg["t"]) - 1
            A["f_txt"].set_text(f"t      {lg['t'][k]:5.2f} s\nv      {lg['v'][k]:5.3f} m/s\n"
                                f"CTE    {lg['cte_meas'][k]*100:+5.1f} cm\nδ      {math.degrees(lg['delta_sent'][k]):+5.1f}°\n"
                                f"{'LOCK HILANG' if lost else 'lock'}{'  (SELESAI)' if done else ''}")
            m = lg["t"] <= tf
            A["cte_line"].set_data(lg["t"][m], lg["cte_meas"][m] * 100)
            A["d_line"].set_data(lg["t"][m], np.degrees(lg["delta_sent"][m]))
        for c_ in cur:
            c_.set_xdata([tf, tf])
        title.set_text(f"Stanley (setelan mobil) vs PPO-Lagrangian ({os.path.basename(os.path.dirname(a.ckpt))})"
                       f"  |  t = {tf:5.2f} s")

    if a.out.lower().endswith(".gif"):
        from matplotlib.animation import FuncAnimation, PillowWriter
        anim = FuncAnimation(fig, frame, frames=times, blit=False)
        anim.save(a.out, writer=PillowWriter(fps=a.fps), dpi=a.dpi)
    else:
        import cv2
        fig.set_dpi(a.dpi)
        fig.canvas.draw()
        w, h = fig.canvas.get_width_height()
        vw = None
        for cc in ("avc1", "mp4v"):                   # H.264 bila tersedia (diputar di browser/VS Code), lalu MPEG-4
            vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*cc), a.fps, (w, h))
            if vw.isOpened():
                print("codec", cc)
                break
        for i, tf in enumerate(times):
            frame(tf)
            fig.canvas.draw()
            img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
            vw.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        vw.release()
    print("->", a.out, f"({len(times)} frame, {T:.1f} s)")
    for n, m in mets.items():
        print(f"{n:14s} RMS CTE {m['cte_rms_cm']:.2f} cm  delta maks {m['steer_maks_deg']:.1f} deg  "
              f"osc {m['osc_amp_deg_>1Hz']:.2f} deg  lock {m['lock_%']:.1f}%  selesai {m['selesai']}")


if __name__ == "__main__":
    main()

"""Animasi disejajarkan posisi s + visualisasi FOV/kamera (file BARU, animasi lama tidak ditimpa).

  python final_fov.py real     # lintasan nyata (sim), 0.11 m/s, noise seed 0 -> figs/anim_real_aligned_s_fov.mp4
  python final_fov.py test     # satu path set uji (contoh ilustratif)   -> figs/anim_testpath_<i>_aligned_s_fov.mp4

Data detektor per frame (stiker yang diolah, p1/p2, arah fit, look-ahead, lock) direkam dengan membungkus
lane_obs.LaneFinish.__call__ di proses ini saja (logika identik, tidak memakai bilangan acak) -> episode identik dengan evaluasi.
Area pandang = tabel visibilitas kamera (bev.yaml + K, D) di dalam crop BEV (0 <= X <= 0.9 m, |Y| <= 0.4 m).
alpha = asin(lookahead_lat / rho) dari detektor (observasi PPO-L), titik look-ahead pada X = rho = 0.40 m.
"""
import argparse
import json
import math
import textwrap

import numpy as np

import final as F
import final_figs as FF
import lane_obs

OUT = FF.OUT
RHO = 0.40

# ----------------------------------------------------------------------------- perekam detektor
REC = []
_ORIG_CALL = lane_obs.LaneFinish.__call__


def _rec_call(self, dashes, rho=0.4):
    r = _ORIG_CALL(self, dashes, rho)
    if getattr(self, "is_clean", False):       # detektor bersih CarEnv (sinyal reward), bukan detektor yang diamati
        return r
    ds = sorted(dashes, key=lambda t: t[0][0])
    p1 = p2 = direction = None
    if ds and (ds[0][1] is not None or len(ds) >= 2):          # salinan logika LaneFinish (hanya untuk digambar)
        p1, d1 = np.asarray(ds[0][0], float), ds[0][1]
        direction = d1
        if len(ds) >= 2:
            p2 = np.asarray(ds[1][0], float)
            dd = p2 - p1
            if np.linalg.norm(dd) > 1e-6:
                dd = dd / np.linalg.norm(dd)
                if d1 is None:
                    direction = dd if dd[0] > 0 else -dd
                elif dd[0] > 0 and abs(math.atan2(dd[0] * d1[1] - dd[1] * d1[0], dd @ d1)) < self.consist:
                    direction = dd
    REC.append(dict(pts=np.array([p for p, _ in ds]) if ds else np.zeros((0, 2)), p1=p1, p2=p2,
                    dir=None if direction is None else np.asarray(direction, float), lock=bool(r.has_lock),
                    la=float(r.lookahead_lat) if r.has_lock else np.nan))
    return r


lane_obs.LaneFinish.__call__ = _rec_call


def run(spec, seed, track=None):
    """track=None -> lintasan nyata (seperti final.real_episode); track=(path, dash_s0) -> path set uji."""
    from car_env import CarEnv, PiStanley, run_car_episode
    from config import PRESETS
    from controllers import RLPolicy
    from optionB import TRACK, scen_kw
    from validate_car import real_track_env
    rl = spec[0] != "stanley"
    if track is None:
        kw = scen_kw("penuh", 0)
        cfg = PRESETS["car_train" if rl else "car"](**kw)
        env = real_track_env(cfg, track_mode=TRACK, v_override=F.V_REAL)
    else:
        cfg = PRESETS["car_train" if rl else "car"](dash_period=0.0855)
        env = CarEnv(cfg, eval_mode=True, track=track[0], dash_s0=track[1], v_override=F.V_REAL)
    ctl = RLPolicy(spec[1]) if rl else PiStanley(k=float(spec[1]))
    REC.clear()
    lg = run_car_episode(env, ctl, seed=seed)
    frames = list(REC)
    assert len(frames) == len(lg["t"]), (len(frames), len(lg["t"]))
    assert all(f["lock"] == bool(h) for f, h in zip(frames, lg["has_lock"])), "rekaman lock tidak cocok dengan log"
    return env, lg, frames


# ----------------------------------------------------------------------------- geometri kamera
class CamGeom:
    def __init__(self, cam):
        from animate_car import visible_outline
        self.cam = cam
        cam.visible(0.5, 0.0)
        self.outline = visible_outline(cam)                         # (X, Y) frame kendaraan
        V = cam._vis
        self.gx = cam.x_min + np.arange(V.shape[0]) * cam._res
        gy = -cam.y_half + np.arange(V.shape[1]) * cam._res
        self.ylo = np.array([gy[r].min() if r.any() else np.nan for r in V])
        self.yhi = np.array([gy[r].max() if r.any() else np.nan for r in V])
        j0 = int(np.argmin(np.abs(gy)))
        self.x_blind = float(self.gx[np.argmax(V[:, j0])])          # X terkecil yang terlihat di Y = 0
        i = int(np.argmax(V[:, j0]))
        self.blind = np.array([[0.0, self.ylo[i]], [self.x_blind, self.ylo[i]], [self.x_blind, self.yhi[i]], [0.0, self.yhi[i]]])
        self.alim = cam.alpha_limits_deg(RHO)                       # (min, maks) [deg]

    def margin_cm(self, pts):
        """Jarak lateral terkecil dari titik-titik (frame kendaraan) ke tepi area pandang pada X yang sama [cm]."""
        out = []
        for X, Y in pts:
            i = int(round((X - self.cam.x_min) / self.cam._res))
            if 0 <= i < len(self.gx) and np.isfinite(self.ylo[i]):
                out.append(min(Y - self.ylo[i], self.yhi[i] - Y))
        return 100 * min(out) if out else np.nan


def sticker_state(env, x, y, th):
    """Visibilitas tiap stiker (tanpa noise, kriteria sama dengan CarEnv._detect) + pusat di frame kendaraan."""
    c = env.cfg.car
    ct, st = math.cos(th), math.sin(th)
    rel = env.dash_xy - [x, y]
    cX = ct * rel[:, 0] + st * rel[:, 1]
    cY = -st * rel[:, 0] + ct * rel[:, 1]
    ang = env.dash_hd - th
    SX = cX[:, None] + np.cos(ang)[:, None] * env._samp[None, :]
    SY = cY[:, None] + np.sin(ang)[:, None] * env._samp[None, :]
    vis = env.cam.visible(SX, SY)
    frac = vis.mean(axis=1)
    vl = frac * c.dash_length
    ok = (frac > 0) & (vl >= c.min_aspect * c.dash_width) & (vl * c.dash_width >= c.min_area_ratio * c.cfg_dash_length * c.dash_width)
    return ok, np.c_[cX, cY], ang


def rect(cx, cy, h, L, W):
    u = np.array([math.cos(h), math.sin(h)])
    n = np.array([-u[1], u[0]])
    return np.array([[cx, cy] + a * u * L / 2 + b * n * W / 2 for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))])


def to_world(pts, x, y, th):
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    return np.asarray(pts) @ R.T + [x, y]


def prepare(name, col, env, lg, frames, path, cg):
    idx, sp, e = FF.project(path, lg["x"], lg["y"])
    n = len(lg["t"])
    vis, used, alpha, margin = [], [], np.full(n, np.nan), np.full(n, np.nan)
    for k in range(n):
        ok, cxy, _ = sticker_state(env, lg["x"][k], lg["y"][k], lg["theta"][k])
        f = frames[k]
        u = set()
        for p in (f["p1"], f["p2"]):
            if p is not None and ok.any():
                cand = np.flatnonzero(ok)
                u.add(int(cand[np.argmin(np.sum((cxy[cand] - p) ** 2, axis=1))]))
        vis.append(ok)
        used.append(u)
        if f["lock"]:
            alpha[k] = math.degrees(math.asin(max(-0.9999, min(0.9999, f["la"] / RHO))))
            margin[k] = cg.margin_cm([p for p in (f["p1"], f["p2"]) if p is not None])
    from evaluate_car import kak
    m = kak(lg)
    return dict(name=name, col=col, env=env, log=lg, frames=frames, idx=idx, sp=sp, e=e, vis=vis, used=used,
                alpha=alpha, margin=margin, m=m, reached=bool(lg["reached"]), cte_det=FF.det_cte(lg))


# ----------------------------------------------------------------------------- animasi
def animate(path, dash_s0, runs, out, title, note, fps=15, ds=0.01, zoom=0.45):
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    from animate_car import vehicle_poly
    env0 = runs[0]["env"]
    cg = CamGeom(env0.cam)
    c = env0.cfg.car
    bnd = FF.bends(path)
    S = np.arange(max(r["sp"][0] for r in runs) + 0.01, min(r["sp"][-1] for r in runs) - 0.005, ds)
    DL, DW = c.dash_length, 0.015

    fig = plt.figure(figsize=(19.2, 10.8))
    gs = fig.add_gridspec(3, 4, height_ratios=[1.15, 1, 1], width_ratios=[1.15, 1, 1, 1.0])
    ax_o = fig.add_subplot(gs[0, 0:2])
    ax_v = [fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[0, 3])]
    ax_z = fig.add_subplot(gs[1:3, 0])
    ax_a = fig.add_subplot(gs[1, 1:3])
    ax_m = fig.add_subplot(gs[2, 1:3])
    ax_c = fig.add_subplot(gs[1, 3])
    ax_l = fig.add_subplot(gs[2, 3])

    # --- dunia: path, stiker dasar, artis per kontroler
    A = {r["name"]: {} for r in runs}
    for ax in (ax_o, ax_z):
        ax.plot(path.xy[:, 0], path.xy[:, 1], color="0.6", lw=1, ls="--", zorder=1)
        ax.set_aspect("equal")
        ax.grid(alpha=0.25)
        for (cx, cy), h in zip(env0.dash_xy, env0.dash_hd):
            ax.add_patch(Polygon(rect(cx, cy, h, DL, DW), closed=True, fc="0.6", ec="none", zorder=2))
    for j, r in enumerate(runs):
        a = A[r["name"]]
        grow = 0.006 if j == 0 else 0.003
        for key, ax in (("o", ax_o), ("z", ax_z)):
            a["fov_" + key] = ax.add_patch(Polygon(cg.outline, closed=True, fc=r["col"], ec=r["col"], alpha=0.13, lw=1.0, zorder=3))
            a["blind_" + key] = ax.add_patch(Polygon(cg.blind, closed=True, fc="none", ec="0.35", hatch="////", lw=0.6, zorder=3))
            a["st_" + key] = [ax.add_patch(Polygon(rect(cx, cy, h, DL + 2 * grow, DW + 2 * grow), closed=True, fc="none",
                                                   ec=r["col"], lw=1.0, visible=False, zorder=4))
                              for (cx, cy), h in zip(env0.dash_xy, env0.dash_hd)]
            a["body_" + key] = ax.add_patch(Polygon(vehicle_poly(0, 0, 0), closed=True, fc=r["col"], ec="k", lw=0.6, alpha=0.55, zorder=6))
            a["tr_" + key] = ax.plot([], [], color=r["col"], lw=1.3, zorder=5)[0]
            a["fit_" + key] = ax.plot([], [], color=r["col"], lw=1.4, ls="-", zorder=7)[0]
            a["ray_" + key] = ax.plot([], [], color=r["col"], lw=1.0, ls=":", zorder=7)[0]
            a["la_" + key] = ax.plot([], [], "o", color=r["col"], mec="k", ms=5, zorder=8)[0]
        a["lost_z"] = ax_z.text(0, 0, "", color="red", fontsize=10, weight="bold", zorder=9)
        ax_o.plot([], [], color=r["col"], lw=6, alpha=0.3, label=f"{r['name']}: area pandang")
    ax_o.plot([], [], color="0.6", lw=5, label="stiker tidak terlihat")
    ax_o.legend(fontsize=7, loc="upper left", ncol=1)
    pad = 0.2
    ax_o.set_xlim(path.xy[:, 0].min() - pad, path.xy[:, 0].max() + pad)
    ax_o.set_ylim(path.xy[:, 1].min() - pad, path.xy[:, 1].max() + pad)
    ax_o.set_title("Lintasan: kedua mobil di posisi s yang SAMA; area pandang kamera + stiker", fontsize=10)
    ax_z.set_title(f"Zoom ±{zoom:.2f} m (skala asli). Garis = fit detektor, titik = look-ahead (X = ρ),\n"
                   "titik-titik = mobil→look-ahead (α), arsir = zona buta, kotak tebal = p1/p2", fontsize=9)

    # --- panel pandangan kamera (frame kendaraan: X ke atas, Y ke kiri)
    V = {}
    for ax, r in zip(ax_v, runs):
        ax.add_patch(Polygon([[0.4, 0], [-0.4, 0], [-0.4, 0.9], [0.4, 0.9]], closed=True, fc="none", ec="0.5", ls="--", lw=0.8))
        ax.add_patch(Polygon(np.c_[cg.outline[:, 1], cg.outline[:, 0]], closed=True, fc=r["col"], alpha=0.10, ec=r["col"], lw=1.2))
        ax.add_patch(Polygon(np.c_[cg.blind[:, 1], cg.blind[:, 0]], closed=True, fc="none", ec="0.35", hatch="////", lw=0.6))
        ax.text(0, cg.x_blind / 2, f"zona buta\nX < {cg.x_blind:.2f} m", ha="center", va="center", fontsize=7, color="0.25")
        th = np.radians(np.linspace(cg.alim[0], cg.alim[1], 60))
        ax.plot(RHO * np.sin(th), RHO * np.cos(th), color="0.4", ls=":", lw=0.8)
        for lim in cg.alim:
            ax.plot([0, 0.9 * math.sin(math.radians(lim))], [0, 0.9 * math.cos(math.radians(lim))], color="0.4", lw=0.7, ls="-.")
        ax.axhline(RHO, color="0.75", lw=0.6)
        ax.text(-0.39, RHO + 0.01, "X = ρ", fontsize=7, color="0.4")
        ax.plot([0], [0], "k^", ms=8)
        ax.set_xlim(0.42, -0.42)
        ax.set_ylim(-0.03, 0.93)
        ax.set_aspect("equal")
        ax.set_xlabel("Y [m] (kiri +)")
        ax.set_ylabel("X [m] (depan)")
        ax.grid(alpha=0.25)
        V[r["name"]] = dict(
            st=[ax.add_patch(Polygon(rect(0, 0, 0, DL, DW), closed=True, fc="0.6", ec="none", visible=False)) for _ in range(40)],
            pts=ax.plot([], [], "x", color="k", ms=5, mew=1)[0],
            fit=ax.plot([], [], color=r["col"], lw=1.8)[0],
            ray=ax.plot([], [], color=r["col"], lw=1.2, ls=":")[0],
            la=ax.plot([], [], "o", color=r["col"], mec="k", ms=7)[0],
            txt=ax.text(0.40, 0.90, "", fontsize=8, family="monospace", va="top", ha="left",
                        bbox=dict(fc="white", ec="0.7", alpha=0.85)),
            ax=ax)
        ax.set_title(f"Pandangan kamera: {r['name']}", fontsize=9, color=r["col"])

    # --- grafik vs s
    for ax in (ax_a, ax_m, ax_c, ax_l):
        FF.shade_bends(ax, bnd, label=False)
        ax.set_xlim(S[0], S[-1])
        ax.grid(alpha=0.3)
    ax_a.axhline(cg.alim[1], color="k", ls="--", lw=0.9)
    ax_a.axhline(cg.alim[0], color="k", ls="--", lw=0.9)
    ax_a.text(S[0], cg.alim[1], f" batas setengah sudut pandang efektif di ρ: +{cg.alim[1]:.1f}°", fontsize=7, va="bottom")
    ax_a.text(S[0], cg.alim[0], f" {cg.alim[0]:.1f}°", fontsize=7, va="top")
    ax_a.set_ylim(cg.alim[0] - 5, cg.alim[1] + 5)
    ax_a.set_ylabel("α [deg]")
    ax_a.set_title("α (sudut titik look-ahead dari detektor) vs s", fontsize=9)
    ax_m.set_ylabel("[cm]")
    ax_m.set_title("margin FOV: jarak lateral terkecil stiker yang dipakai (p1, p2) ke tepi area pandang", fontsize=9)
    mm = np.concatenate([r["margin"][np.isfinite(r["margin"])] for r in runs])
    ax_m.set_ylim(0, max(10, np.nanpercentile(mm, 99.5) + 2))
    ax_m.set_xlabel("posisi di lintasan s [m]")
    ax_c.axhspan(-5, 5, color="green", alpha=0.07)
    ax_c.axhline(0, color="k", lw=0.5)
    cc = np.concatenate([np.abs(r["cte_det"][np.isfinite(r["cte_det"])]) for r in runs])
    lim = max(8, np.percentile(cc, 99.5) + 1)
    ax_c.set_ylim(-lim, lim)
    ax_c.set_title("CTE detektor (KAK) vs s", fontsize=9)
    ax_l.set_ylim(-0.15, 1.25)
    ax_l.set_yticks([0, 1], ["hilang", "lock"])
    ax_l.set_title("lock (0/1)", fontsize=9)
    ax_l.set_xlabel("posisi di lintasan s [m]")
    for j, r in enumerate(runs):
        a = A[r["name"]]
        a["ga"] = ax_a.plot([], [], color=r["col"], lw=1.3, label=r["name"])[0]
        a["gm"] = ax_m.plot([], [], color=r["col"], lw=1.3)[0]
        a["gc"] = ax_c.plot([], [], color=r["col"], lw=1.1)[0]
        a["gl"] = ax_l.step([], [], color=r["col"], lw=1.4, where="post")[0]
        a["off"] = 0.04 * j
    ax_a.legend(fontsize=7, loc="lower left")
    cur = [ax.axvline(S[0], color="k", lw=0.8) for ax in (ax_a, ax_m, ax_c, ax_l)]

    fig.suptitle(title, fontsize=12)
    wrapped = textwrap.wrap(note, 230)
    fig.text(0.005, 0.004, "\n".join(wrapped), fontsize=9, va="bottom", color="#7a1f00")
    bottom = 0.075 + 0.016 * len(wrapped)
    txt = fig.text(0.005, bottom - 0.004, "", family="monospace", fontsize=9, va="top", bbox=dict(fc="#f7f7f7", ec="0.7"))
    fig.tight_layout(rect=(0, bottom + 0.004, 1, 0.96))
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    vw = None
    for codec in ("avc1", "mp4v"):
        vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*codec), fps, (w, h))
        if vw.isOpened():
            break

    for fi, s in enumerate(S):
        blink = (fi // 2) % 2 == 0
        lines = [f"s = {s:5.2f} m"]
        for r in runs:
            a, v_, lg = A[r["name"]], V[r["name"]], r["log"]
            k = min(int(np.searchsorted(np.maximum.accumulate(r["sp"]), s)), len(lg["t"]) - 1)
            x, y, th = lg["x"][k], lg["y"][k], lg["theta"][k]
            f = r["frames"][k]
            lost = not f["lock"]
            ok, cxy, ang = sticker_state(r["env"], x, y, th)
            used = r["used"][k]
            fit_v = la_v = None
            if f["dir"] is not None and f["p1"] is not None and f["lock"]:
                d = f["dir"]
                t0 = (max(0.0, f["p1"][0] - 0.08) - f["p1"][0]) / d[0]
                t1 = (0.9 - f["p1"][0]) / d[0]
                fit_v = np.array([f["p1"] + t0 * d, f["p1"] + t1 * d])
                la_v = np.array([RHO, f["la"]])
            for key in ("o", "z"):
                a["fov_" + key].set_xy(to_world(cg.outline, x, y, th))
                red = lost and blink
                a["fov_" + key].set_facecolor("red" if red else r["col"])
                a["fov_" + key].set_alpha(0.30 if red else 0.13)
                a["blind_" + key].set_xy(to_world(cg.blind, x, y, th))
                a["body_" + key].set_xy(vehicle_poly(x, y, th))
                a["tr_" + key].set_data(lg["x"][:k + 1], lg["y"][:k + 1])
                for i, p_ in enumerate(a["st_" + key]):
                    p_.set_visible(bool(ok[i]))
                    p_.set_linewidth(2.6 if i in used else 0.9)
                if fit_v is not None:
                    fw = to_world(fit_v, x, y, th)
                    lw_ = to_world(la_v[None, :], x, y, th)[0]
                    a["fit_" + key].set_data(fw[:, 0], fw[:, 1])
                    a["ray_" + key].set_data([x, lw_[0]], [y, lw_[1]])
                    a["la_" + key].set_data([lw_[0]], [lw_[1]])
                else:
                    for kk in ("fit_", "ray_", "la_"):
                        a[kk + key].set_data([], [])
            a["lost_z"].set_position((x + 0.03, y + 0.05))
            a["lost_z"].set_text("LOCK HILANG" if lost else "")
            # pandangan kamera
            sel = np.flatnonzero((cxy[:, 0] > -0.05) & (cxy[:, 0] < 0.95) & (np.abs(cxy[:, 1]) < 0.45))[:len(v_["st"])]
            for p_ in v_["st"]:
                p_.set_visible(False)
            for p_, i in zip(v_["st"], sel):
                rr = rect(cxy[i, 1], cxy[i, 0], math.pi / 2 - ang[i], DL, DW if i not in used else DW * 1.8)
                p_.set_xy(rr)
                p_.set_facecolor(r["col"] if ok[i] else "0.65")
                p_.set_edgecolor("k" if i in used else "none")
                p_.set_linewidth(1.2 if i in used else 0)
                p_.set_visible(True)
            v_["pts"].set_data(f["pts"][:, 1] if len(f["pts"]) else [], f["pts"][:, 0] if len(f["pts"]) else [])
            if fit_v is not None:
                v_["fit"].set_data(fit_v[:, 1], fit_v[:, 0])
                v_["ray"].set_data([0, la_v[1]], [0, la_v[0]])
                v_["la"].set_data([la_v[1]], [la_v[0]])
            else:
                v_["fit"].set_data([], [])
                v_["ray"].set_data([], [])
                v_["la"].set_data([], [])
            al, mg = r["alpha"][k], r["margin"][k]
            v_["txt"].set_text(f"α      {al:+6.1f}°\nmargin {mg:5.1f} cm\nstiker {len(f['pts'])} (pakai {len(used)})\n"
                               + ("LOCK HILANG" if lost else "lock"))
            v_["txt"].set_color("red" if lost else "k")
            v_["ax"].set_facecolor("#ffd9d9" if (lost and blink) else "white")
            # grafik
            a["ga"].set_data(r["sp"][:k + 1], r["alpha"][:k + 1])
            a["gm"].set_data(r["sp"][:k + 1], r["margin"][:k + 1])
            a["gc"].set_data(r["sp"][:k + 1], r["cte_det"][:k + 1])
            a["gl"].set_data(r["sp"][:k + 1], lg["has_lock"][:k + 1] + a["off"])
            lines.append(f"{r['name']:13s} tiba t = {lg['t'][k] - lg['t'][0]:5.2f} s | α {al:+5.1f}° | margin {mg:5.1f} cm | "
                         f"CTE det {lg['cte_meas'][k] * 100:+5.1f} cm | e {r['e'][k] * 100:+5.1f} cm | {'LOCK HILANG' if lost else 'lock'}")
        j = min(int(np.searchsorted(path.s, s)), len(path.s) - 1)
        cx, cy = path.xy[j]
        ax_z.set_xlim(cx - zoom, cx + zoom)
        ax_z.set_ylim(cy - zoom * 1.25, cy + zoom * 1.25)
        for c_ in cur:
            c_.set_xdata([s, s])
        txt.set_text("\n".join(lines))
        fig.canvas.draw()
        vw.write(cv2.cvtColor(np.asarray(fig.canvas.buffer_rgba())[:, :, :3], cv2.COLOR_RGB2BGR))
    vw.release()
    plt.close(fig)
    print("->", out, f"({len(S)} frame, {len(S) / fps:.1f} s)")


def _runs(track, seed, path):
    out = []
    for name, spec, col in (("Stanley k=1.0", FF.K1, FF.COL["stanley"]), ("PPO-L c3_s1", ("rl", FF.C3S1), FF.COL["c3s1"])):
        env, lg, frames = run(spec, seed, track)
        cg = CamGeom(env.cam)
        out.append(prepare(name, col, env, lg, frames, path, cg))
    return out


def stats_line(r):
    m = r["m"]
    return (f"{r['name']}: RMS CTE {m['cte_rms_cm']:.2f} cm, lock {m['lock_%']:.1f} %, maks |α detektor| "
            f"{np.nanmax(np.abs(r['alpha'])):.1f}°, margin FOV min {np.nanmin(r['margin']):.1f} cm, "
            f"KAK {'LULUS' if (m['kak_lulus'] and r['reached']) else 'GAGAL'}")


def anim_real(seed=0):
    from validate_car import _track
    tr = _track("photo36@0.003")
    P = tr["path"]
    runs = _runs(None, seed, P)
    for r in runs:
        print(stats_line(r))
    note = ("Keduanya menjaga garis tetap terlihat (lock ~98.5%). PPO-L memakai sudut pandang lebih besar untuk mengikuti garis "
            "lebih rapat.  |  " + "  |  ".join(stats_line(r) for r in runs) +
            f"  |  Seed noise {seed}. Rata-rata 10 seed (final_table.md): lock Stanley 98.42 %, c3 98.53 %; maks |α| geometris "
            "Stanley 14.7°, c3 21.4°.")
    animate(P, tr["dash_s0"], runs, f"{OUT}/anim_real_aligned_s_fov.mp4",
            f"Lintasan nyata (sim), 0.11 m/s, dengan noise (seed {seed}): disejajarkan posisi s + area pandang kamera", note)


def anim_test():
    import final_he as H
    ts = json.load(open("results/car/final_he/testset.json"))
    rows = ts["rows"]
    st = {r["path"]: r for r in rows if r["spec"] == ["stanley", 1.0]}
    c1 = {r["path"]: r for r in rows if r["spec"] == ["rl", FF.C3S1]}
    # Stanley k=1 gagal KAK ATAU kehilangan garis (tidak selesai); c3_s1 lulus -> median selisih RMS CTE
    cand = [i for i in st if (not st[i]["pass"]) and c1[i]["pass"]]
    d = {i: st[i]["cte_rms_cm"] - c1[i]["cte_rms_cm"] for i in cand}
    order = sorted(cand, key=lambda i: d[i])
    pick = order[(len(order) - 1) // 2]
    P, s0, rmin = H.test_paths()[pick]
    runs = _runs((P, s0), H.TEST_NOISE_SEED0 + pick, P)
    for r in runs:
        print(stats_line(r))
    n_lost = sum(1 for i in st if not st[i]["selesai"])
    n_kak = sum(1 for i in st if st[i]["selesai"] and not st[i]["kak_lulus"])
    p_c3 = [np.mean([r["pass"] for r in rows if r["spec"] == ["rl", c]]) * 100 for c in FF.C3]
    lock_k1 = np.mean([st[i]["lock_%"] for i in st])
    lock_c1 = np.mean([c1[i]["lock_%"] for i in c1])
    note = (f"CONTOH ILUSTRATIF: path #{pick} = median selisih RMS CTE (Stanley − c3_s1 = {d[pick]:+.2f} cm) di antara {len(cand)} path "
            f"di mana Stanley k=1 gagal KAK atau kehilangan garis dan c3_s1 lulus (bukan yang paling ekstrem).  |  Statistik 40 path: "
            f"lulus KAK Stanley k=1 {np.mean([st[i]['pass'] for i in st]) * 100:.0f} % (gagal: {n_kak} karena KAK, {n_lost} karena "
            f"garis hilang/tidak selesai), c3_s1 {np.mean([c1[i]['pass'] for i in c1]) * 100:.0f} %, c3 mean 3 seed {np.mean(p_c3):.0f} ± "
            f"{np.std(p_c3):.0f} %; lock rata-rata Stanley {lock_k1:.2f} %, c3_s1 {lock_c1:.2f} %.  |  "
            + "  |  ".join(stats_line(r) for r in runs))
    json.dump(dict(pick=pick, candidates=cand, dcte=d, r_min=rmin, note=note), open(f"{OUT}/anim_test_fov_pick.json", "w"), indent=1)
    print(note)
    animate(P, s0, runs, f"{OUT}/anim_testpath_{pick}_aligned_s_fov.mp4",
            f"Set uji baru, path #{pick} (R_min {rmin:.2f} m), 0.11 m/s, dengan noise: disejajarkan posisi s + area pandang kamera", note)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["real", "test"])
    a = ap.parse_args()
    if a.what == "real":
        anim_real()
    else:
        anim_test()


if __name__ == "__main__":
    main()

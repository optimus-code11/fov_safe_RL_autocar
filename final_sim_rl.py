"""Visualisasi untuk laporan: HANYA PPO-L (tanpa Stanley). Model utama = CAPS s5 (deploy/models/policy_car_opt2_caps_s5.npz,
diekspor dari runs/car_opt2_t05s05_s5/val_best.pt); opt_a_s2 hanya untuk gambar ablasi CAPS.
Setup sama dengan final_sim.py: lintasan nyata (sim), preset car/car_train, 0.11 m/s, dengan noise, 10 seed noise.
Hasil -> results/car/final_sim_rl/ (results/car/final_sim/ tidak ditimpa). Simulator dan model tidak diubah.

  python final_sim_rl.py figs      # gambar 1-4 (PNG 200 dpi + PDF) + angka.json
  python final_sim_rl.py anim      # anim_fov_caps_s5.mp4 (30 fps, >= 1280x720)
  python final_sim_rl.py figs --model opt4   # gambar 1-3 untuk model opt4 terpilih (hanya bila sudah diekspor)
  python final_sim_rl.py episode_csv         # episode_caps_s5_seed0.csv (data per langkah episode fig_sinyal_caps_s5)
"""
import argparse
import json
import math
import os

import numpy as np

import final as F
import final_figs as FF

OUT = "results/car/final_sim_rl"
CAPS = "runs/car_opt2_t05s05_s5/val_best.pt"      # sumber policy_car_opt2_caps_s5.npz (metadata 'source' npz)
OPTA = "runs/car_opt_a_s2/val_best.pt"            # sumber policy_car_opt_a_s2.npz
SEED = 0
COL = "#1a9e4b"
COL_OPTA = "#d6372b"
KAPPA_BEND = 1.0          # |kappa| >= 1/m = tikungan (sama dengan final_figs.bends)
KAPPA_STRAIGHT = 0.3      # |kappa| < 0.3/m = lurus (sama dengan final_sim.weave)
TARGETS = dict(cte=5.0, lock=90.0, osc=5.0, steer=30.0)


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13, "legend.fontsize": 11,
                         "xtick.labelsize": 12, "ytick.labelsize": 12, "figure.titlesize": 14})
    return plt


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=200)
    fig.savefig(f"{OUT}/{name}.pdf")
    print("->", f"{OUT}/{name}.png / .pdf")


def episode(ck, seed=SEED):
    from validate_car import _track
    tr = _track("photo36@0.003")
    P = tr["path"]
    r = FF._ep_job((("rl", ck), seed))
    r["idx"], r["sp"], r["e"] = FF.project(P, r["log"]["x"], r["log"]["y"])
    return tr, P, r


def segments(P):
    """Segmen lintasan: tikungan (|kappa| >= 1/m, arah dari tanda kappa) dan lurus di antaranya."""
    k = FF.curvature(P)
    out, last = [], P.s[0]
    for a, b in FF.bends(P):
        if a - last > 0.05:
            out.append(("lurus", last, a))
        m = (P.s >= a) & (P.s <= b)
        out.append(("tikungan kiri" if np.mean(k[m]) > 0 else "tikungan kanan", a, b))
        last = b
    if P.s[-1] - last > 0.05:
        out.append(("lurus", last, P.s[-1]))
    return out


def shade(ax, segs, label=True):
    cols = {"tikungan kiri": "#dbe8f7", "tikungan kanan": "#f7e2d6"}
    done = set()
    for name, a, b in segs:
        if name in cols:
            ax.axvspan(a, b, color=cols[name], zorder=0, label=name if (label and name not in done) else None)
            done.add(name)


# ----------------------------------------------------------------------------- gambar 1-3 (model utama)
def fig_lintasan(tr, P, r, tag):
    plt = style()
    from matplotlib.collections import LineCollection
    lg = r["log"]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    for (px, py), (ux, uy) in FF._dashes(P, tr["dash_s0"]):
        ax.plot([px - 0.029 * ux, px + 0.029 * ux], [py - 0.029 * uy, py + 0.029 * uy], color="#e3b505", lw=4.5,
                solid_capstyle="butt", zorder=1)
    ax.plot([], [], color="#e3b505", lw=4.5, label="stiker garis")
    cte = np.abs(FF.det_cte(lg))
    pts = np.c_[lg["x"], lg["y"]]
    segs = np.stack([pts[:-1], pts[1:]], 1)
    ok = np.isfinite(cte[1:])
    lc = LineCollection(segs[ok], array=cte[1:][ok], cmap="viridis", norm=plt.Normalize(0, 10), lw=3.0, zorder=3)
    ax.add_collection(lc)
    if (~ok).any():
        ax.add_collection(LineCollection(segs[~ok], colors="0.6", lw=3.0, zorder=3))
        ax.plot([], [], color="0.6", lw=3, label="tanpa lock")
    cb = fig.colorbar(lc, ax=ax, fraction=0.03, pad=0.015, shrink=0.85)
    cb.set_label("|CTE detektor| [cm]")
    ax.plot(lg["x"][0], lg["y"][0], marker="o", ms=11, mfc="white", mec="k", mew=2, zorder=5, label="start")
    ax.annotate("start", (lg["x"][0], lg["y"][0]), xytext=(0, -24), textcoords="offset points", ha="center", fontsize=12)
    for name, a, b in segments(P):
        sm = (a + b) / 2
        j = int(np.searchsorted(P.s, sm))
        x, y, h = P.xy[j, 0], P.xy[j, 1], P.heading[j]
        off = 0.16 if name != "tikungan kanan" else -0.16
        ax.annotate(name, (x, y), xytext=(x - off * math.sin(h), y + off * math.cos(h)), ha="center", va="center", fontsize=12,
                    arrowprops=dict(arrowstyle="-", color="0.5", lw=0.8),
                    bbox=dict(fc="white", ec="0.7", alpha=0.9, boxstyle="round,pad=0.2"))
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.grid(alpha=0.3)
    pad = 0.25
    ax.set_xlim(P.xy[:, 0].min() - pad, P.xy[:, 0].max() + pad)
    ax.set_ylim(P.xy[:, 1].min() - pad, P.xy[:, 1].max() + pad)
    ax.legend(loc="upper left")
    m = r["m"]
    ax.set_title(f"Lintasan nyata (simulasi), {tag}, seed noise {SEED}: RMS CTE {m['cte_rms_cm']:.2f} cm")
    fig.tight_layout()
    return fig


def fig_sinyal(P, r, tag):
    plt = style()
    lg = r["log"]
    segs = segments(P)
    s = r["sp"]
    lock = lg["has_lock"] > 0.5
    fig, ax = plt.subplots(4, 1, figsize=(10, 10), sharex=True, gridspec_kw=dict(height_ratios=[1.2, 1.2, 1.2, 0.6]))
    cte = FF.det_cte(lg)
    he = np.degrees(lg["he_meas"]).copy()
    he[~lock] = np.nan
    ax[0].axhspan(-5, 5, color="green", alpha=0.10, label="target ±5 cm")
    ax[0].plot(s, cte, color=COL, lw=1.4)
    ax[0].set_ylabel("CTE detektor [cm]")
    ax[1].plot(s, he, color=COL, lw=1.4)
    ax[1].set_ylabel("HE detektor [°]")
    ax[2].plot(s, np.degrees(lg["delta_sent"]), color=COL, lw=1.4)
    for v in (25, -25):
        ax[2].axhline(v, color="k", ls="--", lw=1.0)
    ax[2].text(s[0], 25, " batas ±25°", va="bottom", fontsize=11)
    ax[2].set_ylim(-29, 29)
    ax[2].set_ylabel("δ terkirim [°]")
    ax[3].step(s, lock.astype(float), where="post", color=COL, lw=1.4)
    ax[3].set_ylim(-0.2, 1.2)
    ax[3].set_yticks([0, 1], ["hilang", "lock"])
    ax[3].set_ylabel("status")
    ax[3].set_xlabel("posisi di lintasan s [m]")
    for i, a_ in enumerate(ax):
        shade(a_, segs, label=(i == 0))
        if i < 3:
            a_.axhline(0, color="k", lw=0.5)
        a_.grid(alpha=0.3)
    ax[0].legend(loc="lower left", ncol=3)
    m = r["m"]
    fig.suptitle(f"{tag}, lintasan nyata (simulasi), 0.11 m/s, seed noise {SEED}\nRMS CTE {m['cte_rms_cm']:.2f} cm, "
                 f"RMS HE {m['he_rms_deg']:.2f}°, lock {m['lock_%']:.1f} %, δ maks {m['steer_maks_deg']:.1f}°")
    fig.tight_layout()
    return fig


def fig_metrik(rows, tag):
    """rows: 10 episode (satu per seed noise) dengan metrik analyze_run."""
    plt = style()
    spec = [("cte_rms_cm", "RMS CTE [cm]", TARGETS["cte"], "target ≤ 5 cm", (0, 6.5)),
            ("lock_%", "lock [%]", TARGETS["lock"], "target ≥ 90 %", (80, 101)),
            ("osc_amp_deg_>1Hz", "osilasi > 1 Hz [°]", TARGETS["osc"], "target ≤ 5°", (0, 6.5)),
            ("steer_maks_deg", "δ maks [°]", TARGETS["steer"], "batas ≤ 30°", (0, 34))]
    fig, ax = plt.subplots(1, 4, figsize=(12, 4.6))
    rng = np.random.default_rng(0)
    out = {}
    for a_, (k, lab, tgt, tlab, yl) in zip(ax, spec):
        v = np.array([float(r[k]) for r in rows])
        mu, sd = float(v.mean()), float(v.std())
        out[k] = dict(mean=mu, std=sd, min=float(v.min()), max=float(v.max()), n=len(v))
        a_.bar(0, mu, yerr=sd, color=COL, alpha=0.85, capsize=8, width=0.55)
        a_.plot(rng.uniform(-0.15, 0.15, len(v)), v, "o", color="k", ms=4, alpha=0.6, label="tiap seed")
        a_.axhline(tgt, color="#c0392b", ls="--", lw=1.6, label=tlab)
        a_.annotate(f"{mu:.2f} ± {sd:.2f}", (0, max(mu + sd, float(v.max()))), xytext=(0, 6), textcoords="offset points",
                    ha="center", fontsize=12, bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
        a_.text(0.5, tgt, tlab, transform=a_.get_yaxis_transform(), ha="center", va="bottom", fontsize=10, color="#c0392b")
        a_.set_xlim(-0.6, 0.6)
        a_.set_ylim(*yl)
        a_.set_xticks([])
        a_.set_title(lab)
        a_.grid(alpha=0.3, axis="y")
    h, l_ = ax[0].get_legend_handles_labels()
    fig.legend([h[0]], ["tiap seed noise (10)"], loc="lower center", ncol=1, frameon=False)
    fig.suptitle(f"{tag}, lintasan nyata (simulasi), 0.11 m/s: mean ± std {len(rows)} seed noise (garis merah = target)")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig, out


def real_rows(ck):
    """Episode lintasan nyata per seed noise (setup final.real_episode = evaluasi tersimpan)."""
    with F._pool(8) as p:
        return p.map(F._real_job, [(("rl", ck), s) for s in F.NOISE_SEEDS], chunksize=1)


# ----------------------------------------------------------------------------- gambar 4 (ablasi CAPS)
def fig_ablasi(P, rc, ra):
    plt = style()
    segs = segments(P)
    weave = json.load(open("results/car/final_sim/ayunan_setir.json"))
    wc, wa = weave[f"rl:{CAPS}"], weave[f"rl:{OPTA}"]
    fig, ax = plt.subplots(2, 1, figsize=(10, 7.5), sharex=True)
    for r, col, lab in ((rc, COL, "PPO-L CAPS s5 (dengan CAPS)"), (ra, COL_OPTA, "PPO-L opt_a_s2 (tanpa CAPS)")):
        d = np.degrees(r["log"]["delta_sent"])
        ax[0].plot(r["sp"], d, color=col, lw=1.4, label=lab)
    k = np.abs(FF.curvature(P))
    straight = k < KAPPA_STRAIGHT
    for a_ in ax:
        shade(a_, segs, label=False)
        a_.fill_between(P.s, 0, 1, where=straight, transform=a_.get_xaxis_transform(), color="0.92", zorder=0,
                        label="lurus (|κ| < 0.3 m⁻¹)" if a_ is ax[0] else None)
        a_.axhline(0, color="k", lw=0.5)
        a_.grid(alpha=0.3)
    ax[0].set_ylabel("δ terkirim [°]")
    ax[0].legend(loc="upper left", ncol=1, fontsize=10)
    ax[0].set_title(f"Sudut setir terhadap posisi s, seed noise {SEED} (lintasan sama, noise sama)")
    # panel bawah: delta dikurangi rata-rata bergerak 0.15 m (ayunan di sekitar tren), hanya bagian lurus
    for r, col in ((rc, COL), (ra, COL_OPTA)):
        s, d = r["sp"], np.degrees(r["log"]["delta_sent"])
        ks = np.interp(s, P.s, k)
        grid = np.arange(s[0], s[-1], 0.005)
        dg = np.interp(grid, np.maximum.accumulate(s), d)
        w = int(0.15 / 0.005)
        trend = np.convolve(np.pad(dg, (w // 2, w - 1 - w // 2), mode="edge"), np.ones(w) / w, mode="valid")
        res = dg - trend
        res[np.interp(grid, s, ks) >= KAPPA_STRAIGHT] = np.nan
        ax[1].plot(grid, res, color=col, lw=1.2)
    ax[1].set_xlim(min(rc["sp"][0], ra["sp"][0]) - 0.03, max(rc["sp"][-1], ra["sp"][-1]) + 0.03)
    ax[1].set_ylabel("δ − tren 0.15 m [°]\n(hanya bagian lurus)")
    ax[1].set_xlabel("posisi di lintasan s [m]")
    ax[1].text(0.01, 0.95, f"RMS δ di bagian lurus, 10 seed noise:\nCAPS s5 {wc['rms_straight'][0]:.2f} ± {wc['rms_straight'][1]:.2f}°,"
               f"  opt_a_s2 {wa['rms_straight'][0]:.2f} ± {wa['rms_straight'][1]:.2f}°", transform=ax[1].transAxes, va="top",
               fontsize=11, bbox=dict(fc="white", ec="0.7", alpha=0.9))
    fig.suptitle("Ablasi CAPS: ayunan setir opt_a_s2 (tanpa CAPS) di bagian lurus")
    fig.tight_layout()
    return fig, dict(rms_straight_caps=wc["rms_straight"], rms_straight_opta=wa["rms_straight"],
                     tv_per_m_caps=wc["tv_per_m"], tv_per_m_opta=wa["tv_per_m"])


def figs(model):
    os.makedirs(OUT, exist_ok=True)
    if model == "opt4":
        exp = "results/car/opt4/export.json"
        if not os.path.exists(exp):
            raise SystemExit("model opt4 belum diekspor (results/car/opt4/export.json tidak ada) -> gambar *_opt4 tidak dibuat")
        e = json.load(open(exp))
        ck, tag, sfx = e["ckpt"], f"PPO-L opt4 {os.path.basename(e['npz']).replace('.npz', '')}", "opt4"
    else:
        ck, tag, sfx = CAPS, "PPO-L CAPS s5", "caps_s5"
    tr, P, r = episode(ck)
    plt = style()
    save(fig_lintasan(tr, P, r, tag), f"fig_lintasan_{sfx}")
    plt.close("all")
    save(fig_sinyal(P, r, tag), f"fig_sinyal_{sfx}")
    plt.close("all")
    rows = real_rows(ck)
    f3, met = fig_metrik(rows, tag)
    save(f3, f"fig_metrik_{sfx}")
    plt.close("all")
    res = dict(model=tag, ckpt=ck, seed_fig12=SEED, seed0_episode={k: r["m"][k] for k in
               ("cte_rms_cm", "he_rms_deg", "lock_%", "osc_amp_deg_>1Hz", "steer_maks_deg", "kak_lulus", "selesai")},
               metrik_10seed=met, rows=rows)
    if model != "opt4":
        _, _, ra = episode(OPTA)
        f4, abl = fig_ablasi(P, r, ra)
        save(f4, "fig_ablasi_caps")
        plt.close("all")
        res["ablasi"] = abl
        stored = json.load(open("results/car/opt2/rl_real_car_opt2_t05s05.json"))["per_seed"][CAPS]
        res["cek_vs_evaluasi_tersimpan"] = {k: (met[k]["mean"], stored[k]) for k in met}
        ts = json.load(open("results/car/opt2/testset.json"))
        res["set_uji_40"] = dict(caps_s5=ts["per_spec"][f"rl:{CAPS}"], n=ts["n"])
    json.dump(res, open(f"{OUT}/angka_{sfx}.json", "w"), indent=1, default=float)
    print("->", f"{OUT}/angka_{sfx}.json")
    for k, v in met.items():
        print(f"  {k:18s} {v['mean']:.3f} ± {v['std']:.3f}")


# ----------------------------------------------------------------------------- animasi FOV CAPS s5 saja
def anim(seed=SEED, fps=30):
    import cv2
    import final_fov as V
    plt = style()
    from matplotlib.patches import Polygon
    from animate_car import vehicle_poly
    from validate_car import _track
    plt.rcParams.update({"font.size": 12})
    tr = _track("photo36@0.003")
    P = tr["path"]
    env, lg, frames = V.run(("rl", CAPS), seed)
    cg = V.CamGeom(env.cam)
    r = V.prepare("PPO-L CAPS s5", COL, env, lg, frames, P, cg)
    c = env.cfg.car
    DL, DW = c.dash_length, 0.015
    t = lg["t"] - lg["t"][0]
    n = len(t)

    fig = plt.figure(figsize=(16, 9), dpi=100)                    # 1600 x 900 piksel
    gs = fig.add_gridspec(3, 3, width_ratios=[1.55, 1, 1], height_ratios=[1, 1, 1])
    ax_m = fig.add_subplot(gs[:, 0])
    ax_v = fig.add_subplot(gs[0:2, 1:3])
    ax_c = fig.add_subplot(gs[2, 1])
    ax_d = fig.add_subplot(gs[2, 2])
    # peta (zoom mengikuti mobil) + stiker + area pandang
    ax_m.plot(P.xy[:, 0], P.xy[:, 1], color="0.6", lw=1, ls="--", zorder=1)
    for (cx, cy), h in zip(env.dash_xy, env.dash_hd):
        ax_m.add_patch(Polygon(V.rect(cx, cy, h, DL, DW), closed=True, fc="0.6", ec="none", zorder=2))
    st_hl = [ax_m.add_patch(Polygon(V.rect(cx, cy, h, DL + 0.006, DW + 0.006), closed=True, fc="none", ec=COL, lw=1.2,
                                    visible=False, zorder=4)) for (cx, cy), h in zip(env.dash_xy, env.dash_hd)]
    fov = ax_m.add_patch(Polygon(cg.outline, closed=True, fc=COL, ec=COL, alpha=0.15, lw=1.2, zorder=3))
    blind = ax_m.add_patch(Polygon(cg.blind, closed=True, fc="none", ec="0.35", hatch="////", lw=0.6, zorder=3))
    body = ax_m.add_patch(Polygon(vehicle_poly(0, 0, 0), closed=True, fc=COL, ec="k", lw=0.8, alpha=0.7, zorder=6))
    trace, = ax_m.plot([], [], color=COL, lw=1.8, zorder=5)
    fit_m, = ax_m.plot([], [], color="k", lw=1.6, zorder=7)
    ray_m, = ax_m.plot([], [], color="k", lw=1.2, ls=":", zorder=7)
    la_m, = ax_m.plot([], [], "o", color=COL, mec="k", ms=7, zorder=8)
    lost_m = ax_m.text(0, 0, "", color="red", fontsize=13, weight="bold", zorder=9)
    ax_m.set_aspect("equal")
    ax_m.grid(alpha=0.25)
    ax_m.set_xlabel("x [m]")
    ax_m.set_ylabel("y [m]")
    ax_m.set_title("Peta (zoom mengikuti mobil): area pandang kamera,\nstiker terlihat (bingkai hijau), p1/p2 (tebal)")
    ins = ax_m.inset_axes([0.62, 0.02, 0.36, 0.22])
    ins.plot(P.xy[:, 0], P.xy[:, 1], color="0.5", lw=1)
    ins_car, = ins.plot([], [], "o", color=COL, ms=5)
    ins.set_aspect("equal")
    ins.set_xticks([])
    ins.set_yticks([])
    ins.set_title("seluruh lintasan", fontsize=9)
    # pandangan kamera
    ax_v.add_patch(Polygon([[0.4, 0], [-0.4, 0], [-0.4, 0.9], [0.4, 0.9]], closed=True, fc="none", ec="0.5", ls="--", lw=0.8))
    vfov = ax_v.add_patch(Polygon(np.c_[cg.outline[:, 1], cg.outline[:, 0]], closed=True, fc=COL, alpha=0.10, ec=COL, lw=1.4))
    ax_v.add_patch(Polygon(np.c_[cg.blind[:, 1], cg.blind[:, 0]], closed=True, fc="none", ec="0.35", hatch="////", lw=0.6))
    ax_v.text(0, cg.x_blind / 2, f"zona buta X < {cg.x_blind:.2f} m", ha="center", va="center", fontsize=10, color="0.25")
    th = np.radians(np.linspace(cg.alim[0], cg.alim[1], 60))
    ax_v.plot(V.RHO * np.sin(th), V.RHO * np.cos(th), color="0.4", ls=":", lw=1)
    for lim in cg.alim:
        ax_v.plot([0, 0.9 * math.sin(math.radians(lim))], [0, 0.9 * math.cos(math.radians(lim))], color="0.4", lw=0.8, ls="-.")
    ax_v.text(0.39, V.RHO + 0.01, "X = ρ = 0.40 m", fontsize=10, color="0.4")
    ax_v.plot([0], [0], "k^", ms=10)
    vst = [ax_v.add_patch(Polygon(V.rect(0, 0, 0, DL, DW), closed=True, fc="0.6", ec="none", visible=False)) for _ in range(40)]
    vpts, = ax_v.plot([], [], "x", color="k", ms=7, mew=1.5, label="pusat stiker terukur")
    vfit, = ax_v.plot([], [], color="k", lw=2.0, label="garis fit detektor")
    vray, = ax_v.plot([], [], color=COL, lw=1.6, ls=":", label="sinar ke look-ahead (α)")
    vla, = ax_v.plot([], [], "o", color=COL, mec="k", ms=9, label="titik look-ahead")
    vtxt = ax_v.text(0.40, 0.90, "", fontsize=12, family="monospace", va="top", ha="left", bbox=dict(fc="white", ec="0.7", alpha=0.9))
    ax_v.set_xlim(0.42, -0.42)
    ax_v.set_ylim(-0.03, 0.93)
    ax_v.set_aspect("equal")
    ax_v.set_xlabel("Y [m] (kiri +)")
    ax_v.set_ylabel("X [m] (depan)")
    ax_v.grid(alpha=0.25)
    ax_v.legend(loc="center left", fontsize=9, framealpha=0.9)
    ax_v.set_title("Pandangan kamera (frame kendaraan)")
    # panel kecil CTE / delta vs waktu
    cte = r["cte_det"]
    lim = max(8, np.nanpercentile(np.abs(cte), 99.5) + 1)
    ax_c.axhspan(-5, 5, color="green", alpha=0.10)
    ax_c.set_xlim(0, t[-1])
    ax_c.set_ylim(-lim, lim)
    ax_c.set_title("CTE detektor [cm]", fontsize=12)
    ax_c.set_xlabel("t [s]")
    gc, = ax_c.plot([], [], color=COL, lw=1.2)
    ax_d.axhline(25, color="k", ls="--", lw=0.8)
    ax_d.axhline(-25, color="k", ls="--", lw=0.8)
    ax_d.set_xlim(0, t[-1])
    ax_d.set_ylim(-28, 28)
    ax_d.set_title("δ terkirim [°]", fontsize=12)
    ax_d.set_xlabel("t [s]")
    gd, = ax_d.plot([], [], color=COL, lw=1.2)
    for a_ in (ax_c, ax_d):
        a_.axhline(0, color="k", lw=0.5)
        a_.grid(alpha=0.3)
    m = r["m"]
    ttl = fig.suptitle("", fontsize=14)
    fig.text(0.005, 0.005, f"PPO-L CAPS s5 (model uji mobil), lintasan nyata (simulasi), 0.11 m/s, seed noise {seed}. Episode ini: "
             f"RMS CTE {m['cte_rms_cm']:.2f} cm, lock {m['lock_%']:.1f} %, δ maks {m['steer_maks_deg']:.1f}°. "
             f"α = sudut titik look-ahead dari detektor (observasi policy).", fontsize=10, color="0.25")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    out = f"{OUT}/anim_fov_caps_s5.mp4"
    vw = None
    codec = None
    for cc in ("avc1", "mp4v"):
        vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*cc), fps, (w, h))
        if vw.isOpened():
            codec = cc
            break
    for k in range(n):
        f = frames[k]
        x, y, th_ = lg["x"][k], lg["y"][k], lg["theta"][k]
        lost = not f["lock"]
        blink = (k // 6) % 2 == 0
        ok, cxy, ang = V.sticker_state(env, x, y, th_)
        used = r["used"][k]
        fov.set_xy(V.to_world(cg.outline, x, y, th_))
        fov.set_facecolor("red" if (lost and blink) else COL)
        fov.set_alpha(0.30 if (lost and blink) else 0.15)
        blind.set_xy(V.to_world(cg.blind, x, y, th_))
        body.set_xy(vehicle_poly(x, y, th_))
        trace.set_data(lg["x"][:k + 1], lg["y"][:k + 1])
        for i, p_ in enumerate(st_hl):
            p_.set_visible(bool(ok[i]))
            p_.set_linewidth(3.0 if i in used else 1.2)
        fit_v = la_v = None
        if f["dir"] is not None and f["p1"] is not None and f["lock"]:
            d = f["dir"]
            fit_v = np.array([f["p1"] + ((max(0.0, f["p1"][0] - 0.08) - f["p1"][0]) / d[0]) * d,
                              f["p1"] + ((0.9 - f["p1"][0]) / d[0]) * d])
            la_v = np.array([V.RHO, f["la"]])
            fw = V.to_world(fit_v, x, y, th_)
            lw_ = V.to_world(la_v[None, :], x, y, th_)[0]
            fit_m.set_data(fw[:, 0], fw[:, 1])
            ray_m.set_data([x, lw_[0]], [y, lw_[1]])
            la_m.set_data([lw_[0]], [lw_[1]])
            vfit.set_data(fit_v[:, 1], fit_v[:, 0])
            vray.set_data([0, la_v[1]], [0, la_v[0]])
            vla.set_data([la_v[1]], [la_v[0]])
        else:
            for a_ in (fit_m, ray_m, la_m, vfit, vray, vla):
                a_.set_data([], [])
        lost_m.set_position((x + 0.04, y + 0.08))
        lost_m.set_text("LOCK HILANG" if lost else "")
        ax_m.set_xlim(x - 0.55, x + 0.75)
        ax_m.set_ylim(y - 0.9, y + 0.9)
        ins_car.set_data([x], [y])
        sel = np.flatnonzero((cxy[:, 0] > -0.05) & (cxy[:, 0] < 0.95) & (np.abs(cxy[:, 1]) < 0.45))[:len(vst)]
        for p_ in vst:
            p_.set_visible(False)
        for p_, i in zip(vst, sel):
            p_.set_xy(V.rect(cxy[i, 1], cxy[i, 0], math.pi / 2 - ang[i], DL, DW if i not in used else DW * 1.8))
            p_.set_facecolor(COL if ok[i] else "0.65")
            p_.set_edgecolor("k" if i in used else "none")
            p_.set_linewidth(1.4 if i in used else 0)
            p_.set_visible(True)
        vpts.set_data(f["pts"][:, 1] if len(f["pts"]) else [], f["pts"][:, 0] if len(f["pts"]) else [])
        vfov.set_facecolor("red" if (lost and blink) else COL)
        vfov.set_alpha(0.25 if (lost and blink) else 0.10)
        al, mg = r["alpha"][k], r["margin"][k]
        vtxt.set_text(f"t      {t[k]:5.2f} s\nα      {al:+6.1f}°\nmargin {mg:5.1f} cm\nstiker {len(f['pts'])} (pakai {len(used)})\n"
                      + ("LOCK HILANG" if lost else "lock"))
        vtxt.set_color("red" if lost else "k")
        gc.set_data(t[:k + 1], cte[:k + 1])
        gd.set_data(t[:k + 1], np.degrees(lg["delta_sent"][:k + 1]))
        ttl.set_text(f"PPO-L CAPS s5: area pandang kamera dan deteksi garis  |  t = {t[k]:5.2f} s")
        fig.canvas.draw()
        vw.write(cv2.cvtColor(np.asarray(fig.canvas.buffer_rgba())[:, :, :3], cv2.COLOR_RGB2BGR))
    vw.release()
    plt.close(fig)
    print("->", out, f"({n} frame, {n / fps:.1f} s, {w}x{h}, codec {codec})")
    json.dump(dict(file=out, frames=n, fps=fps, width=w, height=h, codec=codec, seed=seed),
              open(f"{OUT}/anim_fov_caps_s5.json", "w"), indent=1)


def anim_peta(seed=SEED, fps=30, preview_s=8.0):
    """Versi demo sederhana: HANYA peta (zoom mengikuti mobil) 1920x1080 tanpa sumbu. Elemen: stiker, mobil, area pandang
    kamera (hijau = garis terdeteksi, merah = lock hilang), stiker terlihat, titik look-ahead; teks judul + t; inset lintasan.
    Episode sama dengan anim(): CAPS s5, lintasan nyata, seed noise 0."""
    import cv2
    import final_fov as V
    plt = style()
    from matplotlib.patches import Polygon
    from animate_car import vehicle_poly
    from validate_car import _track
    tr = _track("photo36@0.003")
    P = tr["path"]
    env, lg, frames = V.run(("rl", CAPS), seed)
    cg = V.CamGeom(env.cam)
    r = V.prepare("PPO-L CAPS s5", COL, env, lg, frames, P, cg)
    c = env.cfg.car
    DL, DW = c.dash_length, 0.015
    t = lg["t"] - lg["t"][0]
    n = len(t)
    RED = "#e0301e"
    WIN_W = 1.9                      # lebar jendela peta [m]; tinggi = 9/16 lebar
    AHEAD = 0.38                     # pusat jendela di depan poros depan [m] (area pandang sampai 0.9 m)

    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor("#fbfbf8")
    for (cx, cy), h in zip(env.dash_xy, env.dash_hd):
        ax.add_patch(Polygon(V.rect(cx, cy, h, DL, DW), closed=True, fc="#e3b505", ec="#8a6d00", lw=0.6, zorder=2))
    st_hl = [ax.add_patch(Polygon(V.rect(cx, cy, h, DL + 0.010, DW + 0.010), closed=True, fc="none", ec=COL, lw=2.5,
                                  visible=False, zorder=4)) for (cx, cy), h in zip(env.dash_xy, env.dash_hd)]
    fov = ax.add_patch(Polygon(cg.outline, closed=True, fc=COL, ec=COL, alpha=0.18, lw=2.0, zorder=3))
    body = ax.add_patch(Polygon(vehicle_poly(0, 0, 0), closed=True, fc="#2b6cb0", ec="k", lw=1.5, alpha=0.95, zorder=6))
    la, = ax.plot([], [], "o", color=COL, mec="k", mew=1.5, ms=14, zorder=8)
    ax.set_aspect("equal")
    ax.axis("off")
    txt = fig.text(0.015, 0.975, "", fontsize=30, va="top", ha="left", family="DejaVu Sans",
                   bbox=dict(fc="white", ec="0.75", alpha=0.85, boxstyle="round,pad=0.4"))
    ins = fig.add_axes([0.835, 0.025, 0.15, 0.15])
    ins.set_facecolor((1, 1, 1, 0.85))
    ins.plot(P.xy[:, 0], P.xy[:, 1], color="0.45", lw=2)
    ins_car, = ins.plot([], [], "o", color="#2b6cb0", mec="k", ms=10)
    ins.set_aspect("equal", adjustable="datalim")
    ins.set_xticks([])
    ins.set_yticks([])
    for sp_ in ins.spines.values():
        sp_.set_edgecolor("0.6")
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    out = f"{OUT}/anim_peta_caps_s5.mp4"
    if os.path.exists(out):
        raise SystemExit(f"{out} sudah ada (tidak ditimpa)")
    vw, codec = None, None
    for cc in ("avc1", "mp4v"):
        vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*cc), fps, (w, h))
        if vw.isOpened():
            codec = cc
            break
    k_prev = int(round(preview_s * fps))
    for k in range(n):
        f = frames[k]
        x, y, th = lg["x"][k], lg["y"][k], lg["theta"][k]
        lost = not f["lock"]
        ok, _, _ = V.sticker_state(env, x, y, th)
        fov.set_xy(V.to_world(cg.outline, x, y, th))
        fov.set_facecolor(RED if lost else COL)
        fov.set_edgecolor(RED if lost else COL)
        fov.set_alpha(0.28 if lost else 0.18)
        body.set_xy(vehicle_poly(x, y, th))
        for i, p_ in enumerate(st_hl):
            p_.set_visible(bool(ok[i]))
        if f["lock"] and f["dir"] is not None:
            p = V.to_world(np.array([[V.RHO, f["la"]]]), x, y, th)[0]
            la.set_data([p[0]], [p[1]])
        else:
            la.set_data([], [])
        cx, cy = x + AHEAD * math.cos(th), y + AHEAD * math.sin(th)
        ax.set_xlim(cx - WIN_W / 2, cx + WIN_W / 2)
        ax.set_ylim(cy - WIN_W * 9 / 32, cy + WIN_W * 9 / 32)
        ins_car.set_data([x], [y])
        txt.set_text(f"PPO-L CAPS s5 (simulasi)\nt = {t[k]:5.2f} s")
        fig.canvas.draw()
        img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
        vw.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        if k == k_prev:
            fig.savefig(f"{OUT}/anim_peta_caps_s5_t{preview_s:.0f}s.png", dpi=100)
    vw.release()
    plt.close(fig)
    print("->", out, f"({n} frame, {n / fps:.1f} s, {w}x{h}, codec {codec}); pratinjau t = {preview_s:.0f} s")


# ----------------------------------------------------------------------------- snapshot (gaya paper acuan)
WP_CSV = "data_real/data/real/track_waypoints_m.csv"


def _snap_frames(P, sp, n_end_margin=0.12):
    """Indeks frame snapshot: start, tengah lurus awal, masuk/keluar tiap tikungan (tengah tikungan untuk tikungan kedua dst.),
    dan dekat ujung. Untuk lintasan nyata: start, lurus, masuk T1 (kiri), keluar T1, masuk T2, di dalam T2 (kanan), dekat ujung."""
    bnd = FF.bends(P)
    s0, s1 = sp[0], sp[-1]
    targets = [("start", s0)]
    if bnd:
        targets.append(("lurus", (s0 + bnd[0][0]) / 2))
    k = FF.curvature(P)
    for i, (a, b) in enumerate(bnd):
        m = (P.s >= a) & (P.s <= b)
        side = "kiri" if np.mean(k[m]) > 0 else "kanan"
        if i == 0:
            targets += [(f"masuk tikungan {side}", a), (f"keluar tikungan {side}", b)]
        else:
            targets += [(f"masuk tikungan {side}", a), (f"di dalam tikungan {side}", (a + b) / 2)]
    targets.append(("dekat ujung", s1 - n_end_margin))
    spm = np.maximum.accumulate(sp)
    out = []
    for lab, s in targets:
        if s < s0 - 1e-9 or s > s1 + 1e-9:
            continue
        j = int(min(np.searchsorted(spm, s), len(sp) - 1))
        if out and abs(sp[j] - sp[out[-1][1]]) < 0.12:          # terlalu rapat: lewati
            continue
        out.append((lab, j))
    return out


def _snap_even(P, sp, n=7, end_margin=0.10):
    """n potret tersebar merata sepanjang s (start .. ujung - end_margin), label = jenis segmen di posisi itu."""
    k = FF.curvature(P)
    spm = np.maximum.accumulate(sp)
    out = []
    for q, s in enumerate(np.linspace(sp[0], sp[-1] - end_margin, n)):
        j = int(min(np.searchsorted(spm, s), len(sp) - 1))
        kk = float(np.interp(sp[j], P.s, k))
        lab = "start" if q == 0 else ("dekat ujung" if q == n - 1 else
                                      ("lurus" if abs(kk) < KAPPA_BEND else ("tikungan kiri" if kk > 0 else "tikungan kanan")))
        out.append((lab, j))
    return out


def fig_snapshot(env, lg, frames, P, cg, dash_s0, snaps, show_wp, tag):
    plt = style()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Polygon
    import final_fov as V
    from animate_car import vehicle_poly
    c = env.cfg.car
    DL, DW = c.dash_length, 0.015
    FOVC, TRC, STC = "#2ca25f", "#08519c", "#e3b505"
    # dua panel bersumbu sama: potret ganjil dan genap, agar area pandang (0.9 m) tidak saling menumpuk.
    # Lintasan lebar -> panel bertumpuk; lintasan tinggi -> panel berdampingan.
    xr, yr = np.ptp(P.xy[:, 0]), np.ptp(P.xy[:, 1])
    tall = yr > 0.6 * xr
    if tall:
        fig, axs = plt.subplots(1, 2, figsize=(7.6, 4.6), sharex=True, sharey=True)
    else:
        fig, axs = plt.subplots(2, 1, figsize=(7.6, 6.4), sharex=True, sharey=True)
    wp = np.loadtxt(WP_CSV, delimiter=",", skiprows=1) if show_wp else None
    numbered = list(enumerate(snaps, 1))
    for pi, ax in enumerate(axs):
        for (cx, cy), h in zip(env.dash_xy, env.dash_hd):
            ax.add_patch(Polygon(V.rect(cx, cy, h, DL, DW * 1.6), closed=True, fc=STC, ec="#8a6d00", lw=0.3, zorder=2))
        if wp is not None:
            ax.plot(wp[:, 0], wp[:, 1], "o", mfc="white", mec="k", mew=0.6, ms=3.2, zorder=3)
        ax.plot(lg["x"], lg["y"], color=TRC, lw=2.2, zorder=4)
        for n, (lab, k) in numbered[pi::2]:
            x, y, th = lg["x"][k], lg["y"][k], lg["theta"][k]
            ok, _, _ = V.sticker_state(env, x, y, th)
            ax.add_patch(Polygon(V.to_world(cg.outline, x, y, th), closed=True, fc=FOVC, ec=FOVC, alpha=0.16, lw=0.9,
                                 zorder=1))
            for i in np.flatnonzero(ok):
                ax.add_patch(Polygon(V.rect(env.dash_xy[i, 0], env.dash_xy[i, 1], env.dash_hd[i], DL + 0.014, DW * 1.6 + 0.014),
                                     closed=True, fc="none", ec=FOVC, lw=1.2, zorder=5))
            ax.add_patch(Polygon(vehicle_poly(x, y, th), closed=True, fc="#9ecae1", ec="k", lw=0.8, zorder=6))
            ax.plot([x], [y], "k.", ms=3, zorder=7)
            ox, oy = 0.14 * math.sin(th), -0.14 * math.cos(th)            # nomor di sisi kanan mobil
            ax.text(x + ox, y + oy, str(n), ha="center", va="center", fontsize=11, weight="bold", zorder=8,
                    bbox=dict(boxstyle="circle,pad=0.15", fc="white", ec="k", lw=0.7))
        ax.set_aspect("equal")
        ax.grid(alpha=0.25, lw=0.5)
        if pi == 0 or not tall:
            ax.set_ylabel("Y [m]")
        if tall or pi == 1:
            ax.set_xlabel("X [m]")
        ax.text(0.02, 0.98, "(a) potret ganjil" if pi == 0 else "(b) potret genap", transform=ax.transAxes, va="top",
                fontsize=11, color="0.3")
    ax = axs[0] if not tall else fig.axes[0]
    hs = [Line2D([], [], color=STC, lw=4, ls=(0, (2, 1)), label="Stiker garis"),
          Line2D([], [], color=TRC, lw=2.2, label="Jejak PPO-L CAPS s5"),
          Patch(fc=FOVC, ec=FOVC, alpha=0.3, label="Area pandang kamera"),
          Patch(fc="none", ec=FOVC, lw=1.1, label="Stiker terlihat")]
    if show_wp:
        hs.append(Line2D([], [], ls="none", marker="o", mfc="white", mec="k", ms=5, label="Waypoint"))
    if tall:
        fig.legend(handles=hs, loc="upper center", ncol=3, fontsize=11, frameon=False, handlelength=2.0, columnspacing=1.4)
        fig.tight_layout(rect=(0, 0, 1, 0.87))
    else:
        ax.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, fontsize=11, frameon=False,
                  borderaxespad=0, handlelength=2.0, columnspacing=1.4)
        fig.tight_layout()
    return fig


def snapshot(which):
    import final_fov as V
    if which == "nyata":
        from validate_car import _track
        tr = _track("photo36@0.003")
        P, s0, track, seed = tr["path"], tr["dash_s0"], None, SEED
        name, tag, show_wp = "fig_snapshot_caps_s5", "lintasan nyata (simulasi)", True
        info = dict(lintasan="nyata (36 stiker, 4 tertutup + 32 waypoint CSV)", seed_noise=SEED)
    else:
        import final_he as H
        ts = json.load(open("results/car/opt2/testset.json"))
        rows = sorted([r for r in ts["rows"] if "t05s05_s5" in str(r["spec"])], key=lambda r: r["cte_rms_cm"])
        med = float(np.median([r["cte_rms_cm"] for r in rows]))
        pick = min(rows, key=lambda r: abs(r["cte_rms_cm"] - med))
        i = int(pick["path"])
        P, s0, rmin = H.test_paths()[i]
        track, seed = (P, s0), H.TEST_NOISE_SEED0 + i
        name, tag, show_wp = "fig_snapshot_caps_s5_uji", f"set uji, lintasan #{i}", False
        info = dict(lintasan=f"set uji 40 lintasan, #{i} (RMS CTE mendekati median {med:.2f} cm)", path=i, r_min=float(rmin),
                    seed_noise=seed, cte_tersimpan=float(pick["cte_rms_cm"]), lulus_tersimpan=bool(pick["pass"]))
    env, lg, frames = V.run(("rl", CAPS), seed, track)
    from evaluate_car import kak
    m = kak(lg)
    cg = V.CamGeom(env.cam)
    _, sp, _ = FF.project(P, lg["x"], lg["y"])
    snaps = _snap_frames(P, sp) if which == "nyata" else _snap_even(P, sp, n=7)
    t = lg["t"] - lg["t"][0]
    fig = fig_snapshot(env, lg, frames, P, cg, s0, snaps, show_wp, tag)
    save(fig, name)
    info.update(rms_cte_cm=m["cte_rms_cm"], rms_he_deg=m["he_rms_deg"], lock_pct=m["lock_%"], kak_lulus=bool(m["kak_lulus"]),
                selesai=bool(lg["reached"]),
                snapshot=[dict(no=n, posisi=lab, s_m=float(sp[k]), t_s=float(t[k]), lock=bool(frames[k]["lock"]),
                               cte_det_cm=float(100 * lg["cte_meas"][k]) if frames[k]["lock"] else None)
                          for n, (lab, k) in enumerate(snaps, 1)])
    json.dump(info, open(f"{OUT}/{name}.json", "w"), indent=1)
    print(f"{name}: RMS CTE {m['cte_rms_cm']:.2f} cm, lulus {m['kak_lulus'] and lg['reached']}")
    for x in info["snapshot"]:
        print(f"  {x['no']}: {x['posisi']:24s} s {x['s_m']:.2f} m  t {x['t_s']:5.2f} s")


CSV_COLS = ("t", "s", "x", "y", "theta", "has_lock", "n_dashes", "cte_m", "he_rad", "cte_true_m", "delta_sent_rad",
            "kappa", "stopped")


def episode_csv(seed=SEED):
    """Data per langkah episode yang sama dengan fig_sinyal_caps_s5 (lintasan nyata, seed noise 0, 0.11 m/s, CAPS s5)
    -> episode_caps_s5_seed0.csv. Memakai F.real_episode (sama dengan FF._ep_job) agar n_dashes/stopped ikut tersimpan."""
    import csv
    from evaluate_car import kak
    from validate_car import _track
    out = f"{OUT}/episode_caps_s5_seed{seed}.csv"
    if os.path.exists(out):
        raise SystemExit(f"{out} sudah ada; tidak ditimpa")
    P = _track("photo36@0.003")["path"]
    lg = F.real_episode(("rl", CAPS), seed)
    m = kak(lg)
    kap = np.interp(lg["s"], P.s, FF.curvature(P))
    t = lg["t"] - lg["t"][0]
    col = dict(t=t, s=lg["s"], x=lg["x"], y=lg["y"], theta=lg["theta"], has_lock=lg["has_lock"], n_dashes=lg["n_dashes"],
               cte_m=lg["cte_meas"], he_rad=lg["he_meas"], cte_true_m=lg["ct"], delta_sent_rad=lg["delta_sent"],
               kappa=kap, stopped=lg["stopped"])
    ints = ("has_lock", "n_dashes", "stopped")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(CSV_COLS)
        for k in range(len(t)):
            w.writerow([str(int(round(col[c][k]))) if c in ints else f"{col[c][k]:.6g}" for c in CSV_COLS])
    lock = lg["has_lock"] > 0.5
    dt = np.diff(t)
    info = dict(baris=len(t), durasi_s=float(t[-1]), dt_rata2_s=float(dt.mean()), dt_min_s=float(dt.min()),
                dt_maks_s=float(dt.max()), rms_cte_det_cm_kak=m["cte_rms_cm"],
                rms_cte_det_cm_csv_lock=float(100 * np.sqrt(np.mean(lg["cte_meas"][lock] ** 2))),
                rms_cte_true_cm=float(100 * np.sqrt(np.mean(lg["ct"] ** 2))), lock_pct=m["lock_%"],
                frame_tanpa_lock=int((~lock).sum()), frame_berhenti=int((lg["stopped"] > 0.5).sum()),
                selesai=bool(lg["reached"]), kak_lulus=bool(m["kak_lulus"]))
    print("->", out)
    print(json.dumps(info, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["figs", "anim", "anim_peta", "snapshot", "snapshot_uji", "episode_csv"])
    ap.add_argument("--model", default="caps", choices=["caps", "opt4"])
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.what == "figs":
        figs(a.model)
    elif a.what == "anim_peta":
        anim_peta()
    elif a.what == "snapshot":
        snapshot("nyata")
    elif a.what == "snapshot_uji":
        snapshot("uji")
    elif a.what == "episode_csv":
        episode_csv()
    else:
        anim()


if __name__ == "__main__":
    main()

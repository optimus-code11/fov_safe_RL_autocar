"""Visualisasi akhir (tanpa training ulang): Stanley k = 1.0 vs PPO-L c3 di lintasan nyata (sim, 0.11 m/s, noise) dan
di set uji baru 40 path. Hasil -> results/car/final/figs/.

  python final_figs.py figs        # fig1..fig5 (+ jalur.json untuk penjelasan "siapa sampai lebih dulu")
  python final_figs.py anim_real   # animasi disejajarkan posisi s di lintasan nyata
  python final_figs.py anim_test   # animasi satu path set uji (Stanley k=1 gagal KAK, c3_s1 lulus; contoh ilustratif)

CTE "detektor" = CTE terukur LaneDetector (metrik KAK, analyze_run). Error lateral "geometris" = jarak bertanda titik poros
depan ke path (+ = kiri path), dihitung dari proyeksi posisi mobil ke path.
"""
import argparse
import json
import math
import os

import numpy as np

import final as F

OUT = "results/car/final/figs"
SEEDS = tuple(range(10))
K1 = ("stanley", 1.0)
C3 = tuple(f"runs/car_final_c3_s{s}/val_best.pt" for s in (1, 2, 3))
C3S1 = C3[0]
KEEP = ("t", "x", "y", "theta", "s", "ct", "cte_meas", "he_meas", "has_lock", "delta_sent", "v", "alpha")
COL = {"stanley": "#1f6fd1", "c3": "#d6372b", "c3s1": "#8b1a12"}
CAR_LEN, CAR_W = 0.24, 0.12            # ukuran gambar mobil [m] (hanya ilustrasi)


# ----------------------------------------------------------------------------- data
def _ep_job(args):
    spec, seed = args
    from evaluate_car import kak
    lg = F.real_episode(spec, seed)
    m = kak(lg)
    m["pass"] = bool(m["kak_lulus"] and m["selesai"])
    return dict(spec=list(spec), seed=seed, log={k: np.asarray(lg[k], dtype=float) for k in KEEP},
                reached=bool(lg["reached"]), m=m)


def real_runs(procs=None):
    specs = [K1] + [("rl", c) for c in C3]
    with F._pool(procs) as p:
        rows = p.map(_ep_job, [(sp, s) for sp in specs for s in SEEDS], chunksize=1)
    return rows


def track():
    from validate_car import _track
    return _track("photo36@0.003")["path"]


def project(path, x, y, win=(-60, 250)):
    """Proyeksi berurutan (indeks tidak melompat mundur jauh) posisi mobil ke path -> (indeks, s, e bertanda kiri +)."""
    xy = path.xy
    idx = np.empty(len(x), dtype=int)
    i = int(np.argmin((xy[:, 0] - x[0]) ** 2 + (xy[:, 1] - y[0]) ** 2))
    for k in range(len(x)):
        a, b = max(0, i + win[0]), min(len(xy), i + win[1])
        j = a + int(np.argmin((xy[a:b, 0] - x[k]) ** 2 + (xy[a:b, 1] - y[k]) ** 2))
        idx[k] = i = j
    hd = path.heading[idx]
    e = (x - xy[idx, 0]) * (-np.sin(hd)) + (y - xy[idx, 1]) * np.cos(hd)
    return idx, path.s[idx], e


def curvature(path):
    return np.gradient(np.unwrap(path.heading), path.s)


def bends(path, k_thr=1.0, merge=0.15, min_len=0.10):
    """Daerah tikungan = |kappa| > k_thr (R < 1/k_thr), segmen yang berdekatan digabung."""
    k = np.abs(curvature(path))
    on = k > k_thr
    segs, start = [], None
    for i, o in enumerate(on):
        if o and start is None:
            start = i
        if not o and start is not None:
            segs.append([path.s[start], path.s[i - 1]])
            start = None
    if start is not None:
        segs.append([path.s[start], path.s[-1]])
    out = []
    for s0, s1 in segs:
        if out and s0 - out[-1][1] < merge:
            out[-1][1] = s1
        else:
            out.append([s0, s1])
    return [tuple(s) for s in out if s[1] - s[0] >= min_len]


def shade_bends(ax, bnd, label=True):
    for i, (a, b) in enumerate(bnd):
        ax.axvspan(a, b, color="0.85", zorder=0, label="tikungan (R < 1 m)" if (label and i == 0) else None)
        ax.text((a + b) / 2, 0.98, f"T{i + 1}", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8, color="0.35")


def on_grid(sp, val, grid):
    """Nilai per langkah -> grid s (interpolasi; s dibuat monoton naik, NaN dibuang)."""
    sp = np.maximum.accumulate(sp)
    m = np.isfinite(val)
    if m.sum() < 2:
        return np.full_like(grid, np.nan)
    u, iu = np.unique(sp[m], return_index=True)
    out = np.interp(grid, u, val[m][iu], left=np.nan, right=np.nan)
    return out


def det_cte(lg):
    c = lg["cte_meas"].copy()
    c[lg["has_lock"] < 0.5] = np.nan
    return c * 100


def group(rows, spec):
    return [r for r in rows if r["spec"] == list(spec)]


# ----------------------------------------------------------------------------- gambar statis
def figs(procs=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(OUT, exist_ok=True)
    P = track()
    bnd = bends(P)
    rows = real_runs(procs)
    for r in rows:
        lg = r["log"]
        r["idx"], r["sp"], r["e"] = project(P, lg["x"], lg["y"])
    st, c3s1 = group(rows, K1), group(rows, ("rl", C3S1))
    c3all = [r for c in C3 for r in group(rows, ("rl", c))]
    s_lo = max(min(r["sp"][0] for r in rows), 0) + 0.02
    s_hi = min(r["sp"][-1] for r in rows) - 0.02
    grid = np.arange(s_lo, s_hi, 0.005)

    # ---------------- fig1: CTE vs s
    fig, ax = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    for a_, key, yl in ((ax[0], "det", "CTE detektor [cm] (metrik KAK)"), (ax[1], "geo", "error lateral geometris [cm]\n(+ = kiri path)")):
        shade_bends(a_, bnd)
        a_.axhspan(-5, 5, color="green", alpha=0.07, label="KAK ±5 cm")
        for name, rr, col, ls in (("Stanley k = 1.0", st, COL["stanley"], "-"), ("PPO-L c3_s1", c3s1, COL["c3s1"], "-")):
            Y = np.array([on_grid(r["sp"], det_cte(r["log"]) if key == "det" else r["e"] * 100, grid) for r in rr])
            mu, sd = np.nanmean(Y, 0), np.nanstd(Y, 0)
            a_.plot(grid, mu, color=col, lw=1.6, ls=ls, label=f"{name} (mean ± std {len(rr)} seed noise)")
            a_.fill_between(grid, mu - sd, mu + sd, color=col, alpha=0.18, lw=0)
        Ys = []
        for c in C3:
            Y = np.array([on_grid(r["sp"], det_cte(r["log"]) if key == "det" else r["e"] * 100, grid) for r in group(rows, ("rl", c))])
            Ys.append(np.nanmean(Y, 0))
        a_.plot(grid, np.nanmean(Ys, 0), color=COL["c3"], lw=1.2, ls="--", label="PPO-L c3 (mean 3 seed training)")
        a_.axhline(0, color="k", lw=0.6)
        a_.set_ylabel(yl)
        a_.grid(alpha=0.3)
    ax[0].legend(fontsize=8, loc="lower left", ncol=2)
    ax[1].set_xlabel("posisi di lintasan s [m]")
    fig.suptitle("Lintasan nyata (sim), v_real 0.11 m/s, dengan noise: CTE terhadap posisi s")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig1_cte_vs_s.png", dpi=130)
    plt.close(fig)

    # ---------------- fig2: zoom dua tikungan, deviasi lateral x10
    EX = 10.0
    # Baris atas: geometri skala asli (zoom). Baris bawah: deviasi x10 dalam koordinat lintasan DILURUSKAN (s mendatar,
    # deviasi x10 tegak, aspek sama). Penggambaran melengkung x10 tidak dipakai: deviasi Stanley di sisi dalam T2 (~5.7 cm)
    # x10 = 57 cm > radius tikungan (~0.5 m), sehingga offset ke dalam melewati pusat lengkung dan jalur tampak terlipat.
    nb = min(2, len(bnd))
    fig, axs = plt.subplots(2, nb, figsize=(8 * nb, 10), gridspec_kw=dict(height_ratios=[1.15, 1]))
    axs = np.atleast_2d(axs).reshape(2, nb)
    nrm = np.stack([-np.sin(P.heading), np.cos(P.heading)], 1)
    k_all = curvature(P)
    for ti, (b0, b1) in enumerate(bnd[:nb]):
        lo, hi = b0 - 0.15, b1 + 0.15
        m = (P.s >= lo) & (P.s <= hi)
        a_, b_ = axs[0, ti], axs[1, ti]
        # (a) skala asli
        for off, ls in ((0.0, "-"), (0.05, "--"), (-0.05, "--")):
            q = P.xy[m] + off * nrm[m]
            a_.plot(q[:, 0], q[:, 1], color="k" if off == 0 else "0.55", lw=2.0 if off == 0 else 0.8, ls=ls,
                    label=("path" if off == 0 else ("±5 cm (KAK)" if off > 0 else None)))
        for name, rr, col in (("Stanley k = 1.0", st, COL["stanley"]), ("PPO-L c3_s1", c3s1, COL["c3s1"])):
            for j, r in enumerate(rr):
                mm = (r["sp"] >= lo) & (r["sp"] <= hi)
                a_.plot(r["log"]["x"][mm], r["log"]["y"][mm], color=col, lw=1.8 if j == 0 else 0.5,
                        alpha=1.0 if j == 0 else 0.35, label=(f"{name} (tebal = seed noise 0, tipis = seed 1–9)" if j == 0 else None))
        a_.set_aspect("equal")
        a_.grid(alpha=0.3)
        sgn = "kiri" if np.mean(k_all[m]) > 0 else "kanan"
        a_.set_title(f"(a) Tikungan T{ti + 1}, belok {sgn}, s {b0:.2f}–{b1:.2f} m: SKALA ASLI", fontsize=10)
        a_.set_xlabel("x [m]")
        a_.set_ylabel("y [m]")
        a_.legend(fontsize=7, loc="best")
        # (b) diluruskan, deviasi x10
        b_.axhspan(-EX * 5, EX * 5, color="green", alpha=0.07, label="±5 cm KAK (×10)")
        b_.axhline(0, color="k", lw=2.0, label="path (diluruskan)")
        for off in (-2.5, 2.5):
            b_.axhline(EX * off, color="0.55", ls=":", lw=0.8)
        for name, rr, col in (("Stanley k = 1.0", st, COL["stanley"]), ("PPO-L c3_s1", c3s1, COL["c3s1"])):
            for j, r in enumerate(rr):
                mm = (r["sp"] >= lo) & (r["sp"] <= hi)
                b_.plot(r["sp"][mm] * 100, EX * r["e"][mm] * 100, color=col, lw=1.8 if j == 0 else 0.5,
                        alpha=1.0 if j == 0 else 0.35, label=(name if j == 0 else None))
        b_.axvspan(b0 * 100, b1 * 100, color="0.85", zorder=0, label=f"tikungan T{ti + 1} (R < 1 m)")
        inner = "atas (+, kiri)" if np.mean(k_all[m]) > 0 else "bawah (−, kanan)"
        b_.text(0.01, 0.98, f"sisi DALAM tikungan = {inner}", transform=b_.transAxes, fontsize=8, va="top",
                bbox=dict(fc="white", ec="none", alpha=0.8))
        ev = np.concatenate([r["e"][(r["sp"] >= lo) & (r["sp"] <= hi)] for r in st + c3s1]) * 100
        y_lo, y_hi = min(-1.0, np.floor(ev.min()) - 1.0), max(1.0, np.ceil(ev.max()) + 1.0)
        b_.set_aspect("equal")
        b_.set_xlim(lo * 100, hi * 100)
        b_.set_ylim(EX * y_lo, EX * y_hi)
        b_.set_xlabel("posisi di lintasan s [cm] (skala asli)")
        b_.set_ylabel(f"deviasi lateral (digambar × {EX:g})")
        yt = np.arange(int(y_lo), int(y_hi) + 1, 1)
        b_.set_yticks(EX * yt, [f"{v:+d} cm" for v in yt])
        x0 = hi * 100 - 0.06 * (hi - lo) * 100
        yb = EX * y_hi - EX * 0.5
        b_.plot([x0, x0], [yb - EX * 2, yb], color="k", lw=3)
        b_.text(x0 - 1, yb - EX * 1, f"2 cm deviasi\n= {EX * 2:.0f} cm di gambar", fontsize=8, va="center", ha="right")
        b_.set_title(f"(b) T{ti + 1}: lintasan diluruskan, DEVIASI LATERAL DIPERBESAR ×{EX:g} (label sumbu = deviasi asli)", fontsize=10)
        b_.grid(alpha=0.3)
        b_.legend(fontsize=7, loc="lower left" if ti == 0 else "lower right")
    fig.suptitle("Dua tikungan lintasan nyata (sim, 0.11 m/s, noise). Versi melengkung ×10 tidak dipakai: deviasi Stanley "
                 "di sisi dalam T2 (~5.7 cm) ×10 = 57 cm\n> radius tikungan (~0.5 m), sehingga penggambaran terlipat. "
                 "Baris (b) memakai koordinat lintasan diluruskan.", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig2_zoom_tikungan_x10.png", dpi=130)
    plt.close(fig)

    # ---------------- fig3: batang metrik
    def met(r):
        c = np.abs(det_cte(r["log"]))
        c = c[np.isfinite(c)]
        m = r["m"]
        return {"|CTE| > 3 cm [% waktu]": 100 * np.mean(c > 3), "|CTE| > 5 cm [% waktu]": 100 * np.mean(c > 5),
                "CTE maks [cm]": m["cte_maks_cm"], "RMS CTE [cm]": m["cte_rms_cm"], "RMS HE [deg]": m["he_rms_deg"],
                "lock [%]": m["lock_%"], "osc > 1 Hz [deg]": m["osc_amp_deg_>1Hz"]}
    keys = list(met(st[0]))
    groups = [("Stanley k = 1.0\n(±std 10 seed noise)", [met(r) for r in st], COL["stanley"], "noise"),
              ("PPO-L c3\n(±std 3 seed training)", [{k: np.mean([met(r)[k] for r in group(rows, ("rl", c))]) for k in keys} for c in C3],
               COL["c3"], "train"),
              ("PPO-L c3_s1\n(±std 10 seed noise)", [met(r) for r in c3s1], COL["c3s1"], "noise")]
    fig, axs = plt.subplots(2, 4, figsize=(15, 7))
    for a_, k in zip(axs.ravel(), keys):
        for j, (name, vals, col, _) in enumerate(groups):
            v = np.array([x[k] for x in vals])
            a_.bar(j, v.mean(), yerr=v.std(), color=col, capsize=4)
            a_.annotate(f"{v.mean():.2f}", (j, v.mean() + v.std()), xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8)
        a_.margins(y=0.12)
        a_.set_xticks(range(len(groups)), [g[0].split("\n")[0] for g in groups], fontsize=7)
        a_.set_title(k, fontsize=10)
        a_.grid(alpha=0.3, axis="y")
        if k.startswith("lock"):
            a_.set_ylim(97.5, 99.2)
    axs.ravel()[-1].axis("off")
    axs.ravel()[-1].text(0.0, 0.5, "\n".join(g[0].replace("\n", " ") for g in groups) +
                         "\n\nCTE = CTE detektor (metrik KAK),\nframe dengan lock.", fontsize=9, va="center")
    fig.suptitle("Lintasan nyata (sim), 0.11 m/s, dengan noise")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig3_batang_metrik.png", dpi=130)
    plt.close(fig)

    # ---------------- fig4: CDF |CTE|
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for name, rr, col, ls in (("Stanley k = 1.0", st, COL["stanley"], "-"), ("PPO-L c3 (3 seed)", c3all, COL["c3"], "--"),
                              ("PPO-L c3_s1", c3s1, COL["c3s1"], "-")):
        c = np.abs(np.concatenate([det_cte(r["log"]) for r in rr]))
        c = np.sort(c[np.isfinite(c)])
        ax.plot(c, np.arange(1, len(c) + 1) / len(c), color=col, ls=ls, lw=1.8,
                label=f"{name}: median {np.median(c):.2f}, p90 {np.percentile(c, 90):.2f}, p99 {np.percentile(c, 99):.2f} cm")
    for v in (3, 5):
        ax.axvline(v, color="0.4", ls=":", lw=1)
        ax.text(v, 0.02, f" {v} cm", fontsize=8, color="0.3")
    ax.set_xlim(0, 15)
    ax.set_xlabel("|CTE detektor| [cm]")
    ax.set_ylabel("fraksi frame (lock) ≤ x")
    ax.set_title("CDF |CTE|: lintasan nyata (sim), 0.11 m/s, 10 seed noise")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig4_cdf_cte.png", dpi=130)
    plt.close(fig)

    # ---------------- fig5: set uji baru
    ts = json.load(open("results/car/final_he/testset.json"))
    trows = ts["rows"]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))
    labels, cols = [], []
    for k in F.KAK_KS:
        labels.append(f"Stanley\nk = {k}")
        cols.append(COL["stanley"] if k == 1.0 else "#8fb3e6")
    labels += ["PPO-L c3\n(mean ± std\n3 seed)", "PPO-L\nc3_s1"]
    cols += [COL["c3"], COL["c3s1"]]
    for a_, key, yl in ((axs[0], "pass", "lulus KAK [%]"), (axs[1], "cte_rms_cm", "RMS CTE [cm]")):
        vals, errs = [], []
        for k in F.KAK_KS:
            rr = [r for r in trows if r["spec"] == ["stanley", k]]
            vals.append(np.mean([float(r[key]) for r in rr]) * (100 if key == "pass" else 1))
            errs.append(0.0)
        per = [np.mean([float(r[key]) for r in trows if r["spec"] == ["rl", c]]) * (100 if key == "pass" else 1) for c in C3]
        vals += [np.mean(per), per[0]]
        errs += [np.std(per), 0.0]
        for i, (v, e_) in enumerate(zip(vals, errs)):
            a_.bar(i, v, yerr=e_ if e_ > 0 else None, color=cols[i], capsize=5)
            a_.annotate(f"{v:.1f}" if key != "pass" else f"{v:.0f} %", (i, v + e_), xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=9)
        a_.margins(y=0.1)
        a_.set_xticks(range(len(vals)), labels, fontsize=8)
        a_.set_ylabel(yl)
        a_.grid(alpha=0.3, axis="y")
        if key == "cte_rms_cm":
            a_.axhline(5, color="0.4", ls=":", lw=1)
            a_.text(len(vals) - 0.5, 5, "batas KAK 5 cm", fontsize=8, va="bottom", ha="right")
    r = ts["paths"]["r_min"]
    fig.suptitle(f"Set uji baru: {len(r)} path acak (seed baru), R_min nyata {min(r):.2f}–{max(r):.2f} m, 0.11 m/s, dengan noise\n"
                 "Stanley: nilai atas 40 path (kontroler deterministik, tanpa seed training); c3: std antar 3 seed training", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig5_set_uji_baru.png", dpi=130)
    plt.close(fig)

    # ---------------- data untuk poin 7 (panjang jalur & waktu sampai)
    def jalur(rr):
        L = [float(np.sum(np.hypot(np.diff(r["log"]["x"]), np.diff(r["log"]["y"])))) for r in rr]
        T = [float(r["log"]["t"][-1] - r["log"]["t"][0]) for r in rr]
        V = [float(np.mean(r["log"]["v"])) for r in rr]
        k = curvature(P)
        IN = [float(100 * np.mean(np.sign(k[r["idx"]][np.abs(k[r["idx"]]) > 1.0]) * r["e"][np.abs(k[r["idx"]]) > 1.0])) for r in rr]
        return dict(L=L, T=T, V=V, inside_cm=IN, reached=[r["reached"] for r in rr])
    J = {"stanley_k1": jalur(st)} | {os.path.basename(os.path.dirname(c)): jalur(group(rows, ("rl", c))) for c in C3}
    dT = np.array(J["stanley_k1"]["T"]) - np.array(J["car_final_c3_s1"]["T"])
    dL = np.array(J["stanley_k1"]["L"]) - np.array(J["car_final_c3_s1"]["L"])
    J["paired_stanley_minus_c3_s1"] = dict(dT=dT.tolist(), dL=dL.tolist(), n_stanley_first=int(np.sum(dT < 0)), n=len(dT))
    J["bends"] = bnd
    J["note"] = ("L = panjang jalur titik poros depan dari start sampai selesai; T = waktu tempuh; inside_cm = rata-rata error "
                 "lateral ke sisi DALAM tikungan (|kappa| > 1/m), + = memotong tikungan.")
    json.dump(J, open(f"{OUT}/jalur.json", "w"), indent=1)
    for n, d in J.items():
        if isinstance(d, dict) and "L" in d:
            print(f"{n:18s} L {np.mean(d['L']):.3f} ± {np.std(d['L']):.3f} m | T {np.mean(d['T']):.2f} ± {np.std(d['T']):.2f} s | "
                  f"v {np.mean(d['V']):.4f} | ke dalam {np.mean(d['inside_cm']):+.2f} cm")
    print(f"berpasangan (seed noise sama) Stanley − c3_s1: dL {dL.mean()*100:+.2f} ± {dL.std()*100:.2f} cm, "
          f"dT {dT.mean():+.2f} ± {dT.std():.2f} s, Stanley lebih dulu di {int(np.sum(dT < 0))}/{len(dT)} seed")
    print("tikungan:", [(round(a, 2), round(b, 2)) for a, b in bnd])
    print("->", OUT)


# ----------------------------------------------------------------------------- animasi (disejajarkan posisi s)
def _car_poly(x, y, th):
    c, s = math.cos(th), math.sin(th)
    rear = -CAR_LEN + 0.05
    pts = [(rear, -CAR_W / 2), (0.05, -CAR_W / 2), (0.05, CAR_W / 2), (rear, CAR_W / 2)]
    return [(x + px * c - py * s, y + px * s + py * c) for px, py in pts]


def animate_aligned(path, runs, out, title, note=None, fps=15, ds=0.01, zoom=0.30, dash=None):
    """runs: list dict(name, col, log, idx, sp, e). Frame ke-i: semua mobil di posisi lintasan s_i yang sama."""
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    bnd = bends(path)
    s_lo = max(r["sp"][0] for r in runs) + 0.01
    s_hi = min(r["sp"][-1] for r in runs) - 0.005
    S = np.arange(s_lo, s_hi, ds)
    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], width_ratios=[1.25, 1, 1])
    ax_o = fig.add_subplot(gs[0, :2])
    ax_z = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[0, 2])
    ax_d = fig.add_subplot(gs[1, 1:])
    for a_ in (ax_o, ax_z):
        a_.plot(path.xy[:, 0], path.xy[:, 1], color="0.6", lw=1, ls="--")
        if dash is not None:
            for (px, py), (ux, uy) in dash:
                a_.plot([px - 0.029 * ux, px + 0.029 * ux], [py - 0.029 * uy, py + 0.029 * uy], color="#e3b505", lw=4,
                        solid_capstyle="butt", zorder=1)
        a_.set_aspect("equal")
        a_.grid(alpha=0.3)
    ax_o.set_title("Lintasan (posisi kedua mobil di titik s yang SAMA)")
    ax_z.set_title(f"Zoom ±{zoom:.2f} m (skala asli)")
    A = {}
    for r in runs:
        A[r["name"]] = dict(
            tr_o=ax_o.plot([], [], color=r["col"], lw=1.4, label=r["name"])[0],
            tr_z=ax_z.plot([], [], color=r["col"], lw=1.6)[0],
            car_o=ax_o.add_patch(Polygon(_car_poly(0, 0, 0), closed=True, fc=r["col"], ec="k", alpha=0.55)),
            car_z=ax_z.add_patch(Polygon(_car_poly(0, 0, 0), closed=True, fc=r["col"], ec=r["col"], lw=1.5, alpha=0.35)),
            cte=ax_c.plot([], [], color=r["col"], lw=1.3, label=r["name"])[0],
            ecur=ax_d.plot([], [], color=r["col"], lw=1.3)[0],
            cte_det=det_cte(r["log"]))
    ax_o.legend(fontsize=8, loc="upper left")
    for a_ in (ax_c, ax_d):
        shade_bends(a_, bnd, label=(a_ is ax_c))
        a_.axhspan(-5, 5, color="green", alpha=0.07)
        a_.axhline(0, color="k", lw=0.5)
        a_.set_xlim(S[0], S[-1])
        a_.grid(alpha=0.3)
    ax_c.set_title("CTE detektor (metrik KAK) vs s")
    ax_c.set_ylabel("[cm]")
    ax_d.set_title("error lateral geometris vs s (+ = kiri path)")
    ax_d.set_xlabel("posisi di lintasan s [m]")
    ax_d.set_ylabel("[cm]")
    allc = np.concatenate([np.abs(A[r["name"]]["cte_det"][np.isfinite(A[r["name"]]["cte_det"])]) for r in runs])
    lim = max(8, np.percentile(allc, 99.5) + 1)
    ax_c.set_ylim(-lim, lim)
    alle = np.concatenate([np.abs(r["e"]) for r in runs]) * 100
    lim_e = max(6, alle.max() + 1)
    ax_d.set_ylim(-lim_e, lim_e)
    ax_c.legend(fontsize=6, loc="lower right")
    pad = 0.15
    ax_o.set_xlim(path.xy[:, 0].min() - pad, path.xy[:, 0].max() + pad)
    ax_o.set_ylim(path.xy[:, 1].min() - pad, path.xy[:, 1].max() + pad)
    cur = [ax_c.axvline(S[0], color="k", lw=0.8), ax_d.axvline(S[0], color="k", lw=0.8)]
    fig.suptitle(title, fontsize=12)
    bottom = 0.10
    if note:
        import textwrap
        wrapped = textwrap.wrap(note, 190)
        fig.text(0.01, 0.005, "\n".join(wrapped), fontsize=9, va="bottom", color="#7a1f00")
        bottom += 0.018 * len(wrapped)
    txt = fig.text(0.01, bottom - 0.005, "", family="monospace", fontsize=9, va="top",
                   bbox=dict(fc="#f7f7f7", ec="0.7"))
    fig.tight_layout(rect=(0, bottom + 0.005, 1, 0.95))
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    vw = None
    for cc in ("avc1", "mp4v"):
        vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*cc), fps, (w, h))
        if vw.isOpened():
            break
    for s in S:
        lines = [f"s = {s:5.2f} m"]
        for r in runs:
            lg, a = r["log"], A[r["name"]]
            k = int(np.searchsorted(np.maximum.accumulate(r["sp"]), s))
            k = min(k, len(lg["t"]) - 1)
            x, y, th = lg["x"][k], lg["y"][k], lg["theta"][k]
            a["tr_o"].set_data(lg["x"][:k + 1], lg["y"][:k + 1])
            a["tr_z"].set_data(lg["x"][:k + 1], lg["y"][:k + 1])
            a["car_o"].set_xy(_car_poly(x, y, th))
            a["car_z"].set_xy(_car_poly(x, y, th))
            a["cte"].set_data(r["sp"][:k + 1], a["cte_det"][:k + 1])
            a["ecur"].set_data(r["sp"][:k + 1], r["e"][:k + 1] * 100)
            lines.append(f"{r['name'].split('  (')[0]:14s} tiba di s ini pada t = {lg['t'][k] - lg['t'][0]:5.2f} s  e {r['e'][k] * 100:+5.1f} cm  "
                         f"CTE det {lg['cte_meas'][k] * 100:+5.1f} cm  δ {math.degrees(lg['delta_sent'][k]):+5.1f}°")
        j = int(np.searchsorted(path.s, s))
        j = min(j, len(path.s) - 1)
        cx, cy = path.xy[j]
        ax_z.set_xlim(cx - zoom, cx + zoom)
        ax_z.set_ylim(cy - zoom * 0.75, cy + zoom * 0.75)
        for c_ in cur:
            c_.set_xdata([s, s])
        txt.set_text("   ".join(lines[:1]) + "\n" + "\n".join(lines[1:]))
        fig.canvas.draw()
        img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
        vw.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    vw.release()
    plt.close(fig)
    print("->", out, f"({len(S)} frame, {len(S) / fps:.1f} s)")


def anim_real(seed=0):
    from validate_car import _track
    tr = _track("photo36@0.003")
    P = tr["path"]
    runs = []
    for name, spec, col in (("Stanley k=1.0", K1, COL["stanley"]), ("PPO-L c3_s1", ("rl", C3S1), COL["c3s1"])):
        r = _ep_job((spec, seed))
        r["idx"], r["sp"], r["e"] = project(P, r["log"]["x"], r["log"]["y"])
        r.update(name=f"{name}  (RMS CTE {r['m']['cte_rms_cm']:.2f} cm)", col=col)
        runs.append(r)
    dash = _dashes(P, tr["dash_s0"])
    animate_aligned(P, runs, f"{OUT}/anim_real_aligned_s.mp4",
                    f"Lintasan nyata (sim), 0.11 m/s, dengan noise (seed {seed}): disejajarkan posisi s, bukan waktu",
                    note="Waktu tiap mobil di posisi s ditampilkan di kotak teks. Kotak zoom = skala asli.", dash=dash)


def _dashes(P, s0, period=0.0855):
    ss = np.arange(s0, P.s[-1], period)
    hd = np.interp(ss, P.s, np.unwrap(P.heading))
    return [((float(np.interp(s, P.s, P.xy[:, 0])), float(np.interp(s, P.s, P.xy[:, 1]))), (math.cos(h), math.sin(h)))
            for s, h in zip(ss, hd)]


def anim_test():
    import final_he as H
    ts = json.load(open("results/car/final_he/testset.json"))
    rows = ts["rows"]
    st = {r["path"]: r for r in rows if r["spec"] == ["stanley", 1.0]}
    c1 = {r["path"]: r for r in rows if r["spec"] == ["rl", C3S1]}
    cand = [i for i in st if not st[i]["pass"] and c1[i]["pass"]]
    d = {i: st[i]["cte_rms_cm"] - c1[i]["cte_rms_cm"] for i in cand}
    order = sorted(cand, key=lambda i: d[i])
    pick = order[(len(order) - 1) // 2]
    paths = H.test_paths()
    P, s0, rmin = paths[pick]
    from car_env import CarEnv, PiStanley, run_car_episode
    from config import PRESETS
    from controllers import RLPolicy
    from evaluate_car import kak
    runs = []
    for name, spec, col in (("Stanley k=1.0", K1, COL["stanley"]), ("PPO-L c3_s1", ("rl", C3S1), COL["c3s1"])):
        cfg = PRESETS["car"](dash_period=0.0855) if spec[0] == "stanley" else PRESETS["car_train"](dash_period=0.0855)
        ctl = PiStanley(k=1.0) if spec[0] == "stanley" else RLPolicy(spec[1])
        env = CarEnv(cfg, eval_mode=True, track=P, dash_s0=s0, v_override=F.V_REAL)
        lg = run_car_episode(env, ctl, seed=H.TEST_NOISE_SEED0 + pick)
        m = kak(lg)
        r = dict(log={k: np.asarray(lg[k], dtype=float) for k in KEEP}, m=m)
        r["idx"], r["sp"], r["e"] = project(P, r["log"]["x"], r["log"]["y"])
        ok = m["kak_lulus"] and lg["reached"]
        r.update(name=f"{name}  (RMS CTE {m['cte_rms_cm']:.2f} cm, KAK {'LULUS' if ok else 'GAGAL'})", col=col)
        runs.append(r)
    n_all = len(st)
    p_k1 = np.mean([st[i]["pass"] for i in st]) * 100
    p_c1 = np.mean([c1[i]["pass"] for i in c1]) * 100
    p_c3 = [np.mean([r["pass"] for r in rows if r["spec"] == ["rl", c]]) * 100 for c in C3]
    n_rev = sum(1 for i in st if st[i]["pass"] and not c1[i]["pass"])
    note = (f"CONTOH ILUSTRATIF: path #{pick} dipilih sebagai median selisih RMS CTE (Stanley − c3_s1 = {d[pick]:+.2f} cm) di antara "
            f"{len(cand)} path di mana Stanley k=1 gagal KAK dan c3_s1 lulus (bukan yang paling ekstrem). "
            f"Statistik {n_all} path: lulus KAK Stanley k=1 {p_k1:.0f} %, c3_s1 {p_c1:.0f} %, c3 mean 3 seed "
            f"{np.mean(p_c3):.0f} ± {np.std(p_c3):.0f} %; sebaliknya (Stanley lulus, c3_s1 gagal): {n_rev} path.")
    json.dump(dict(pick=pick, candidates=cand, dcte=d, r_min=rmin, note=note), open(f"{OUT}/anim_test_pick.json", "w"), indent=1)
    print(note)
    animate_aligned(P, runs, f"{OUT}/anim_testpath_{pick}_aligned_s.mp4",
                    f"Set uji baru, path #{pick} (R_min {rmin:.2f} m), 0.11 m/s, dengan noise: disejajarkan posisi s",
                    note=note, dash=_dashes(P, s0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["figs", "anim_real", "anim_test"])
    ap.add_argument("--procs", type=int, default=None)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.what == "figs":
        figs(a.procs)
    elif a.what == "anim_real":
        anim_real()
    else:
        anim_test()


if __name__ == "__main__":
    main()

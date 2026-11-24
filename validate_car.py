"""Validasi & identifikasi sistem preset car: Stanley di simulator vs log Stanley mobil asli.

  python validate_car.py --stage all      # fit dinamika -> fit noise -> laporan (results/car/validation)
  python validate_car.py --stage report   # hanya laporan dari fit.json yang sudah ada

Langkah:
  1. Lintasan nyata: waypoint (32 pusat stiker) -> spline penghalus (residu ~1 cm) + 0.3 m lurus di belakang.
     Varian "uniform": segmen antar-stiker disamakan ke periode 8.54 cm (koreksi perspektif foto).
  2. Data nyata (baris armed): CTE, HE, delta_sent, lock; kecepatan fisik = encoder x c (bentuk dari encoder,
     skala dari visual odometry), digeser 4 frame (encoder terlambat ~0.13 s terhadap VO).
  3. Simulasi CarEnv + PiStanley (k = 1.0) dengan dt dan profil kecepatan replay dari log.
  4. Penyejajaran berdasarkan JARAK TEMPUH (bukan waktu).
  5. Fit: tahap A (dinamika, tanpa noise, sinyal nyata dihaluskan): delay d, g_L, g_R, offset posisi awal s_off,
     skala kecepatan c_v. Tahap B (noise): skala noise per stiker agar residu frekuensi tinggi (sinyal - median
     filter 15 frame) cocok dengan log. Tahap C: Monte Carlo 20 seed dengan noise -> metrik vs log.
"""
import argparse
import json
import math
import os
import time

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d

from car_model import DensePath, load_run_log, load_waypoints, smooth_track

OUT = "results/car/validation"
ARM_ROW = 151                      # baris log pertama armed (README tugas: baris 151)
ENC_SHIFT = 4                      # frame: encoder terlambat terhadap VO (korelasi maks)
ENC_TO_MPS = 0.2262 * 8.54 / 8.30  # VO/encoder (LS) x koreksi skala BEV (periode 8.3 cm di BEV vs 8.54 cm)
STATIC_CTE, STATIC_HE_DEG = 0.0112, -2.76   # rata-rata 151 frame statis sebelum armed
LEAD_IN = 0.3
PERIOD = 0.0854


# ----------------------------------------------------------------------------- lintasan
def uniform_waypoints(wp, period=PERIOD):
    """Pertahankan arah tiap segmen antar-stiker, samakan panjangnya ke `period` (foto berperspektif:
    jarak antar-stiker di foto 7.2-9.8 cm padahal periode nyata konstan)."""
    d = np.diff(wp, axis=0)
    u = d / np.linalg.norm(d, axis=1, keepdims=True)
    return np.vstack([wp[:1], wp[0] + np.cumsum(u * period, axis=0)])


PERIOD_36 = 0.0855                 # [m] stiker 5.8 cm + celah 2.75 cm (data pengguna, 22 Nov 2026)
N_HIDDEN = 4                       # stiker tertutup mobil di foto (sebelum stiker pertama CSV)


def prepend_hidden(wp, n=N_HIDDEN, period=PERIOD_36):
    """Tambah n stiker lurus sebelum stiker pertama, searah segmen awal (lintasan 36 stiker, ~3.07 m)."""
    u = (wp[1] - wp[0]) / np.linalg.norm(wp[1] - wp[0])
    pre = np.array([wp[0] - u * period * i for i in range(n, 0, -1)])
    return np.vstack([pre, wp])


def build_track(mode="photo", smooth_m=0.007):
    """mode: "photo" (32 stiker CSV), "uniform" (32, jarak disamakan), "photo36" (36 stiker: 4 tertutup + CSV).
    dash_s0 = panjang busur stiker PERTAMA lintasan; pose(s_off, ...) selalu diukur dari stiker pertama CSV (wp0)
    supaya s_off hasil validasi tetap bermakna sama."""
    wp = load_waypoints()
    if mode == "uniform":
        wp = uniform_waypoints(wp)
    n_pre = 0
    if mode == "photo36":
        wp = prepend_hidden(wp)
        n_pre = N_HIDDEN
    xy, s_wp, resid = smooth_track(wp, smooth_m=smooth_m, lead_in=LEAD_IN)
    path = DensePath(xy)
    dash_s0 = float(s_wp[0])
    s_ref = float(s_wp[n_pre])

    def pose(s_off, lat, dpsi):
        """Pose titik poros depan: s_off [m] di depan stiker pertama CSV (wp0) sepanjang path, lat [m] (+ kiri garis),
        dpsi [rad] (+ = mobil menghadap ke kiri garis)."""
        s = s_ref + s_off
        i = int(np.clip(np.searchsorted(path.s, s), 0, path.n - 1))
        h = path.heading[i]
        p = path.xy[i] + lat * np.array([-math.sin(h), math.cos(h)])
        return (p[0], p[1], h + dpsi)

    return dict(path=path, dash_s0=dash_s0, pose=pose, resid=resid, wp=wp, s_wp=s_wp, mode=mode, s_ref=s_ref)


# hasil validasi terpilih (results/car/validation/fit.json, model M4_servo_ratio, d = 2)
SELECTED_TRACK = "photo@0.003"     # residu spline 4 mm: residu 1 cm memangkas kelengkungan tikungan kanan ~45%
SELECTED_S_OFF = 0.058             # [m] poros depan 5.8 cm di depan stiker pertama saat start


def real_track_env(cfg=None, track_mode=SELECTED_TRACK, s_off=SELECTED_S_OFF, init_static=True, **env_kw):
    """CarEnv di lintasan nyata dengan pose awal hasil validasi (evaluasi Stanley/RL; BUKAN untuk training)."""
    from car_env import CarEnv
    from config import PRESETS
    cfg = cfg or PRESETS["car"]()
    tr = _track(track_mode)
    lat, dpsi = (-STATIC_CTE, -math.radians(STATIC_HE_DEG)) if init_static else (0.0, 0.0)
    return CarEnv(cfg, eval_mode=True, track=tr["path"], dash_s0=tr["dash_s0"], init_pose=tr["pose"](s_off, lat, dpsi),
                  **env_kw)


# ----------------------------------------------------------------------------- data nyata
def real_data():
    d = load_run_log()
    n = len(d["t"])
    lost, stop = 0, None
    for i in range(ARM_ROW, n):                       # baris berhenti: lost >= 8 (go False), seperti Pi
        lost = 0 if d["has_lock"][i] > 0 else lost + 1
        if lost >= 8:
            stop = i
            break
    rows = np.arange(ARM_ROW, stop + 1)
    enc = np.nan_to_num(d["v_meas_mps"])
    v_enc = np.roll(enc, -ENC_SHIFT)[rows] * ENC_TO_MPS
    v_enc[: int(0.3 / 0.0333)] = 0.0                  # encoder 0 sebelum roda berputar (hindari roll wrap)
    dt = np.diff(d["t"])[rows]                        # dt langkah k = t[k+1]-t[k]
    lock = d["has_lock"][rows] > 0
    return dict(rows=rows, t=d["t"][rows] - d["t"][ARM_ROW], dt=dt, v=v_enc, lock=lock,
                cte=d["cte_m"][rows], he=d["he_rad"][rows], delta=d["delta_sent_rad"][rows],
                delta_cmd=d["delta_cmd_rad"][rows], n_dashes=d["n_dashes"][rows], stop_row=stop,
                rl0=float(d["delta_sent_rad"][ARM_ROW - 1]))


def smooth_sig(x, lock, win=15):
    """Median filter 15 frame pada bagian yang lock (nilai tanpa lock diisi interpolasi)."""
    x = np.asarray(x, dtype=float)
    idx = np.arange(len(x))
    ok = lock & np.isfinite(x)
    xi = np.interp(idx, idx[ok], x[ok]) if ok.any() else x
    return median_filter(xi, win, mode="nearest")


def hf_residual(x, lock, win=15):
    """Residu frekuensi tinggi seperti analisis tugas: sinyal - median filter 15 frame (hanya frame lock)."""
    x = np.asarray(x, dtype=float)[lock]
    return x - median_filter(x, win, mode="nearest")


# ----------------------------------------------------------------------------- simulasi
def make_cfg(params, noise=None, **extra):
    from config import PRESETS
    kw = dict(actuator_delay=int(params.get("d", 0)), g_left=params.get("gL", 1.0), g_right=params.get("gR", 1.0),
              wheel_offset_deg=params.get("off_deg", 0.0))
    kw.update(noise if noise else dict(noise_pos=0.0, noise_dir_deg=0.0, spike_prob=0.0, spike_pos=0.0, spike_dir_deg=0.0))
    kw.update(extra)
    return PRESETS["car"](**kw)


def simulate(params, track, real, noise=None, seed=0, init_static=True, bias=False):
    """Jalankan Stanley Pi di lintasan nyata. params: d, gL, gR, s_off, cv (skala kecepatan), off_deg."""
    from car_env import CarEnv, PiStanley, run_car_episode
    extra = {}
    if bias:
        extra.update(bias_cte=STATIC_CTE, bias_he_deg=STATIC_HE_DEG)
    cfg = make_cfg(params, noise, **extra)
    lat, dpsi = (-STATIC_CTE, -math.radians(STATIC_HE_DEG)) if (init_static and not bias) else (0.0, 0.0)
    pose = track["pose"](params.get("s_off", 0.0), lat, dpsi)
    cv = params.get("cv", 1.0)
    n = len(real["v"])
    v = np.concatenate([real["v"] * cv, np.full(400, np.mean(real["v"][-60:]) * cv)])   # setelah log: lanjut
    dts = np.concatenate([real["dt"], np.full(400, np.median(real["dt"]))])
    env = CarEnv(cfg, eval_mode=True, track=track["path"], dash_s0=track["dash_s0"], init_pose=pose,
                 v_profile=v, dt_seq=dts, init_rl=real["rl0"])
    lg = run_car_episode(env, PiStanley(), seed=seed, max_steps=n + 400)
    lg["dist"] = np.concatenate([[0.0], np.cumsum(lg["v"][1:] * np.r_[dts[:len(lg["v"]) - 1]])])
    return lg


def real_dist(real, cv=1.0):
    return np.concatenate([[0.0], np.cumsum(real["v"][:-1] * cv * real["dt"][:-1])])


def compare(lg, real, cv=1.0, grid_step=0.01, smooth=True):
    """Bandingkan sim vs real sebagai fungsi jarak tempuh. Return dict metrik + sinyal di grid."""
    sr = real_dist(real, cv)
    ss = lg["dist"]
    s_end = min(sr[-1], ss[-1])
    g = np.arange(0.02, s_end, grid_step)
    out = dict(s_end_real=float(sr[-1]), s_end_sim=float(ss[-1]), grid=g)
    lock_r, lock_s = real["lock"], lg["has_lock"] > 0
    for key, xr, xs, sc in (("delta", real["delta"], lg["delta_sent"], 180 / np.pi),
                            ("cte", real["cte"], lg["cte_meas"], 100.0),
                            ("he", real["he"], lg["he_meas"], 180 / np.pi)):
        lr = np.ones_like(lock_r) if key == "delta" else lock_r
        ls = np.ones_like(lock_s) if key == "delta" else lock_s
        yr = smooth_sig(xr, lr) if smooth else xr
        ys = smooth_sig(xs, ls) if smooth else xs
        # jarak tidak menurun ketat saat mobil diam: ambil titik unik
        ur, ir = np.unique(sr, return_index=True)
        us, is_ = np.unique(ss, return_index=True)
        gr = np.interp(g, ur, yr[ir]) * sc
        gs = np.interp(g, us, ys[is_]) * sc
        out[key + "_real"], out[key + "_sim"] = gr, gs
        out["rms_diff_" + key] = float(np.sqrt(np.mean((gr - gs) ** 2)))
    return out


def kak_metrics_sim(lg):
    """Metrik seperti analyze_run.metrics: CTE pada langkah dengan lock (armed = seluruh episode)."""
    lock = lg["has_lock"] > 0
    cte = lg["cte_meas"][lock] * 100
    he = np.degrees(lg["he_meas"][lock])
    return dict(cte_rms_cm=float(np.sqrt(np.mean(cte ** 2))), cte_max_cm=float(np.max(cte)),
                cte_min_cm=float(np.min(cte)), he_rms_deg=float(np.sqrt(np.mean(he ** 2))),
                steer_max_deg=float(np.degrees(np.max(np.abs(lg["delta_sent"])))),
                lock_pct=float(100 * lock.mean()), steps=int(lg["steps"]), reached=bool(lg["reached"]),
                true_ct_rms_cm=float(100 * np.sqrt(np.mean(lg["ct"] ** 2))))


def kak_metrics_real(real):
    lock = real["lock"]
    cte = real["cte"][lock] * 100
    he = np.degrees(real["he"][lock])
    return dict(cte_rms_cm=float(np.sqrt(np.mean(cte ** 2))), cte_max_cm=float(np.max(cte)),
                cte_min_cm=float(np.min(cte)), he_rms_deg=float(np.sqrt(np.mean(he ** 2))),
                steer_max_deg=float(np.degrees(np.max(np.abs(real["delta"])))),
                lock_pct=float(100 * lock.mean()), steps=len(real["t"]))


# ----------------------------------------------------------------------------- fit tahap A (dinamika)
SCALES = dict(delta=1.0, cte=1.0, he=3.0, end=0.05)   # deg, cm, deg, m -> J tak berdimensi


def objective_terms(params, track, real):
    lg = simulate(params, track, real)
    c = compare(lg, real, cv=params.get("cv", 1.0))
    terms = dict(delta=c["rms_diff_delta"] / SCALES["delta"], cte=c["rms_diff_cte"] / SCALES["cte"],
                 he=c["rms_diff_he"] / SCALES["he"], end=abs(c["s_end_sim"] - c["s_end_real"]) / SCALES["end"])
    return terms, c, lg


def objective(params, track, real):
    t, _, _ = objective_terms(params, track, real)
    return t["delta"] + t["cte"] + t["he"] + t["end"]


BOUNDS = dict(gL=(0.3, 2.0), gR=(0.5, 4.0), s_off=(-0.25, 0.30), cv=(0.85, 1.15), off_deg=(-3, 3), gs=(0.2, 2.0))
SERVO_RATIO = 6.0 / 2.0   # servo_us_per_deg_right / _left di config Pi
_TRACKS = {}


def _track(mode):
    """mode = "photo" | "uniform" | "photo36", opsional "@<smooth_m>" (default 0.007 -> residu spline ~1 cm)."""
    if mode not in _TRACKS:
        base, _, sm = mode.partition("@")
        _TRACKS[mode] = build_track(base, smooth_m=float(sm) if sm else 0.007)
    return _TRACKS[mode]


def fit_one(job):
    """Nelder-Mead untuk satu (model, d, mode lintasan). job = dict(name, d, mode, free, fixed, starts)."""
    from scipy.optimize import minimize
    real = real_data()
    tr = _track(job["mode"])
    free, fixed = job["free"], dict(job["fixed"], d=job["d"])

    def unpack(x):
        p = dict(fixed)
        for k, v in zip(free, x):
            lo, hi = BOUNDS["gL" if k == "g" else k]
            p[k] = float(np.clip(v, lo, hi))
            if k == "gs":
                p[k] = float(np.clip(v, *BOUNDS["gs"]))
        if "g" in p:
            p["gL"] = p["gR"] = p.pop("g")
        if "gs" in p:                        # servo linier simetris: gL = gs, gR = SERVO_RATIO * gs
            gs = p.pop("gs")
            p["gL"], p["gR"] = gs, SERVO_RATIO * gs
        return p

    def f(x):
        pen = sum(max(0, BOUNDS["gL" if k == "g" else k][0] - v) + max(0, v - BOUNDS["gL" if k == "g" else k][1])
                  for k, v in zip(free, x))
        return objective(unpack(x), tr, real) + 100 * pen

    if not free:
        p = unpack([])
        terms, c, lg = objective_terms(p, tr, real)
        return dict(name=job["name"], mode=job["mode"], d=job["d"], params=p, J=float(sum(terms.values())),
                    terms=terms, nfev=1, sim=kak_metrics_sim(lg), s_end_sim=c["s_end_sim"], s_end_real=c["s_end_real"])
    best = None
    for x0 in job["starts"]:
        r = minimize(f, x0, method="Nelder-Mead",
                     options=dict(xatol=1e-3, fatol=1e-3, maxfev=job.get("maxfev", 250), initial_simplex=None))
        if best is None or r.fun < best.fun:
            best = r
    p = unpack(best.x)
    terms, c, lg = objective_terms(p, tr, real)
    return dict(name=job["name"], mode=job["mode"], d=job["d"], params=p, J=float(best.fun), terms=terms,
                nfev=int(best.nfev), sim=kak_metrics_sim(lg), s_end_sim=c["s_end_sim"], s_end_real=c["s_end_real"])


MODELS = {
    # nama: (parameter bebas, nilai tetap, titik awal)
    "M0_nominal": ([], dict(gL=1.0, gR=1.0, s_off=0.0, cv=1.0), [[]]),
    "M1_sym_g": (["g", "s_off", "cv"], {}, [[1.0, 0.0, 1.0], [0.7, 0.1, 1.0]]),
    "M2_asym_g": (["gL", "gR", "s_off", "cv"], {}, [[0.6, 1.4, 0.0, 1.0], [0.9, 1.0, 0.1, 1.0], [0.5, 2.0, -0.1, 1.0]]),
    "M4_servo_ratio": (["gs", "s_off", "cv"], {}, [[0.5, 0.0, 1.0], [0.7, 0.05, 1.0]]),
    "M3_asym_g_offset": (["gL", "gR", "s_off", "cv", "off_deg"], {},
                         [[0.6, 1.4, 0.0, 1.0, 0.0], [0.5, 2.0, 0.05, 1.0, 1.0]]),
}


def stage_a(models=("M0_nominal", "M1_sym_g", "M2_asym_g", "M3_asym_g_offset"), delays=(0, 1, 2, 3, 4),
            modes=("photo", "uniform"), procs=None):
    from multiprocessing import Pool
    jobs = []
    for name in models:
        free, fixed, starts = MODELS[name]
        for mode in modes:
            for d in delays:
                jobs.append(dict(name=name, d=d, mode=mode, free=free, fixed=fixed, starts=starts,
                                 maxfev=1 if not free else 300))
    t0 = time.time()
    with Pool(procs or min(len(jobs), os.cpu_count() or 4)) as pool:
        res = pool.map(fit_one, jobs, chunksize=1)
    print(f"tahap A: {len(jobs)} fit dalam {time.time() - t0:.0f} s")
    return res


# ----------------------------------------------------------------------------- fit tahap B (noise)
def noise_stats(cte, he, lock):
    rc, rh = hf_residual(cte, lock) * 100, np.degrees(hf_residual(he, lock))
    return dict(cte_std=float(np.std(rc)), cte_p99=float(np.percentile(np.abs(rc), 99)),
                he_std=float(np.std(rh)), he_p99=float(np.percentile(np.abs(rh), 99)))


def noise_dict(x):
    pos, ddeg, sp, spos, sdir = x
    return dict(noise_pos=pos, noise_dir_deg=ddeg, spike_prob=sp, spike_pos=spos, spike_dir_deg=sdir)


def _noise_eval(args):
    params, mode, x, seeds = args
    real = real_data()
    tr = _track(mode)
    out = []
    for s in seeds:
        lg = simulate(params, tr, real, noise=noise_dict(x), seed=s)
        st = noise_stats(lg["cte_meas"], lg["he_meas"], lg["has_lock"] > 0)
        st.update(kak_metrics_sim(lg))
        out.append(st)
    return {k: float(np.mean([o[k] for o in out])) for k in out[0] if not isinstance(out[0][k], bool)}


def stage_b(params, mode, procs=None):
    """Grid kecil noise per stiker: cocokkan std & p99 residu CTE/HE dengan log (rata-rata 4 seed)."""
    from multiprocessing import Pool
    real = real_data()
    target = noise_stats(real["cte"], real["he"], real["lock"])
    grid = []
    for pos in (0.0, 0.002, 0.004, 0.006):
        for ddeg in (0.0, 2.0, 4.0, 6.0):
            for sp, spos, sdir in ((0.0, 0.0, 0.0), (0.02, 0.01, 20.0), (0.05, 0.01, 20.0), (0.05, 0.02, 30.0)):
                grid.append((pos, ddeg, sp, spos, sdir))
    t0 = time.time()
    with Pool(procs or os.cpu_count() or 4) as pool:
        res = pool.map(_noise_eval, [(params, mode, x, (0, 1, 2, 3)) for x in grid], chunksize=2)

    def loss(st):
        return sum(((st[k] - target[k]) / target[k]) ** 2 for k in ("cte_std", "cte_p99", "he_std", "he_p99"))

    order = np.argsort([loss(r) for r in res])
    print(f"tahap B: {len(grid)} kombinasi dalam {time.time() - t0:.0f} s")
    return dict(target=target, best=noise_dict(grid[order[0]]), best_stats=res[order[0]], best_loss=float(loss(res[order[0]])),
                top5=[dict(noise=noise_dict(grid[i]), stats=res[i], loss=float(loss(res[i]))) for i in order[:5]])


# ----------------------------------------------------------------------------- tahap C (laporan)
def _mc_one(args):
    params, mode, noise, seed, bias = args
    real = real_data()
    lg = simulate(params, _track(mode), real, noise=noise, seed=seed, bias=bias)
    c = compare(lg, real, cv=params.get("cv", 1.0))
    st = kak_metrics_sim(lg)
    st.update(noise_stats(lg["cte_meas"], lg["he_meas"], lg["has_lock"] > 0))
    st.update(osc_amp_deg=_osc(lg), s_end=c["s_end_sim"])
    return st, {k: c[k] for k in ("grid", "delta_sim", "cte_sim", "he_sim")}


def _osc(lg):
    import importlib.util
    from car_model import data_dir
    spec = importlib.util.spec_from_file_location("pi_analyze", os.path.join(data_dir(), "pi_code", "analyze_run.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    amp, _ = m.osc_amp_deg(lg["t"], lg["delta_sent"])
    return float(amp)


def sensitivity(params, mode):
    """Perubahan J (tanpa noise) bila satu parameter digeser +-langkah, lainnya tetap."""
    real = real_data()
    tr = _track(mode)
    J0 = objective(params, tr, real)
    steps = dict(gL=0.1, gR=0.15, s_off=0.03, cv=0.03, off_deg=0.5)
    out = dict(J0=J0)
    for k, st in steps.items():
        if k not in params:
            continue
        for sg in (-1, 1):
            p = dict(params)
            p[k] = params[k] + sg * st
            out[f"{k}{'+' if sg > 0 else '-'}{st}"] = objective(p, tr, real) - J0
    for dd in (-1, 1):
        if 0 <= params["d"] + dd <= 6:
            p = dict(params, d=params["d"] + dd)
            out[f"d{dd:+d}"] = objective(p, tr, real) - J0
    return out


def stage_c(fit, out, n_seeds=20, procs=None):
    from multiprocessing import Pool
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    best = fit["best_a"]
    params, mode, noise = best["params"], best["mode"], fit["stage_b"]["best"]
    real = real_data()
    with Pool(procs or os.cpu_count() or 4) as pool:
        mc = pool.map(_mc_one, [(params, mode, noise, s, False) for s in range(n_seeds)])
        mc_bias = pool.map(_mc_one, [(params, mode, noise, s, True) for s in range(n_seeds)])
    det = _mc_one((params, mode, None, 0, False))

    def summ(lst):
        keys = [k for k in lst[0][0] if not isinstance(lst[0][0][k], bool)]
        return {k: dict(mean=float(np.mean([x[0][k] for x in lst])), std=float(np.std([x[0][k] for x in lst])))
                for k in keys} | dict(reached_frac=float(np.mean([x[0]["reached"] for x in lst])))

    fit["stage_c"] = dict(params=params, mode=mode, noise=noise, n_seeds=n_seeds, mc=summ(mc),
                          mc_bias_hypothesis=summ(mc_bias), deterministic=det[0],
                          sensitivity=sensitivity(params, mode))
    # ---- plot overlay vs jarak
    cr = compare(simulate(params, _track(mode), real), real, cv=params.get("cv", 1.0), smooth=False)
    fig, ax = plt.subplots(4, 1, figsize=(11, 12), sharex=True)
    for a_, key, lab in zip(ax, ("cte", "he", "delta"), ("CTE terukur [cm]", "HE terukur [deg]", "delta_sent [deg]")):
        a_.plot(cr["grid"], cr[key + "_real"], color="k", lw=0.8, label="mobil asli (log)")
        G = mc[0][1]["grid"]
        Y = np.array([np.interp(G, m[1]["grid"], m[1][key + "_sim"]) for m in mc])
        a_.fill_between(G, np.percentile(Y, 10, 0), np.percentile(Y, 90, 0), color="C3", alpha=0.25,
                        label=f"sim + noise (p10-p90, {n_seeds} seed)")
        a_.plot(det[1]["grid"], det[1][key + "_sim"], color="C3", lw=1.4, label="sim tanpa noise (dihaluskan)")
        a_.set_ylabel(lab); a_.grid(alpha=0.3); a_.axhline(0, color="k", lw=0.4)
    ax[0].axhspan(-5, 5, color="green", alpha=0.06)
    ax[0].legend(fontsize=8, loc="upper left")
    # kelengkungan lintasan sebagai acuan posisi tikungan
    tr = _track(mode)
    s_axle = np.arange(0, cr["grid"][-1], 0.01)
    k = tr["path"].curvature(25)
    s0 = tr["dash_s0"] + params.get("s_off", 0.0)
    ax[3].plot(s_axle, np.interp(s0 + s_axle, tr["path"].s, k), color="C0")
    ax[3].set_ylabel("kelengkungan lintasan\ndi poros depan [1/m]"); ax[3].grid(alpha=0.3)
    ax[3].set_xlabel("jarak tempuh sejak armed [m]")
    p = params
    fig.suptitle(f"Stanley k=1.0: sim vs mobil asli (lintasan {mode}, d={p['d']}, gL={p['gL']:.2f}, gR={p['gR']:.2f}, "
                 f"s_off={p.get('s_off', 0):+.3f} m, cv={p.get('cv', 1):.3f})", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "overlay.png"), dpi=130)
    plt.close(fig)
    # ---- residu noise
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    rr = hf_residual(real["cte"], real["lock"]) * 100, np.degrees(hf_residual(real["he"], real["lock"]))
    lg = simulate(params, _track(mode), real, noise=noise, seed=0)
    rs = hf_residual(lg["cte_meas"], lg["has_lock"] > 0) * 100, np.degrees(hf_residual(lg["he_meas"], lg["has_lock"] > 0))
    for a_, r1, r2, lab, lim in zip(ax, rr, rs, ("residu CTE [cm]", "residu HE [deg]"), (8, 20)):
        b = np.linspace(-lim, lim, 61)
        a_.hist(r1, b, alpha=0.5, density=True, label="mobil asli")
        a_.hist(r2, b, alpha=0.5, density=True, label="sim (seed 0)")
        a_.set_yscale("log"); a_.set_xlabel(lab); a_.legend(); a_.grid(alpha=0.3)
    fig.suptitle("Residu frekuensi tinggi (sinyal - median filter 15 frame)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "noise_residual.png"), dpi=130)
    plt.close(fig)
    return fit


# ----------------------------------------------------------------------------- audit gain servo (tanpa training ulang)
SERVO_HYP = {"A": "M4_servo_ratio", "B": "M1_sym_g", "C": "M2_asym_g"}   # A: gR = 3 gL ; B: gL = gR ; C: bebas


def stage_servo(out_dir="results/car/audit_servo", delays=(1, 2, 3), mode=SELECTED_TRACK, procs=None):
    """Fit ulang log run 21 Nov dengan hipotesis gain servo A/B/C (Nelder-Mead, sama dengan tahap A) di lintasan terpilih.
    Hasil -> <out_dir>/fit_servo.json (fit.json tidak diubah)."""
    from multiprocessing import Pool
    jobs = []
    for h, name in SERVO_HYP.items():
        free, fixed, starts = MODELS[name]
        for d in delays:
            jobs.append(dict(name=name, hyp=h, d=d, mode=mode, free=free, fixed=fixed, starts=starts, maxfev=300))
    t0 = time.time()
    with Pool(procs or len(jobs)) as pool:
        res = pool.map(fit_one, jobs, chunksize=1)
    real = kak_metrics_real(real_data())
    for r, j in zip(res, jobs):
        r["hyp"] = j["hyp"]
        r["wheel_at_25"] = dict(left_deg=25 * r["params"]["gL"], right_deg=25 * r["params"]["gR"])
    os.makedirs(out_dir, exist_ok=True)
    json.dump(dict(results=res, real=real, mode=mode), open(os.path.join(out_dir, "fit_servo.json"), "w"), indent=1)
    print(f"audit servo: {len(jobs)} fit, {time.time() - t0:.0f} s. Log nyata: RMS CTE {real['cte_rms_cm']:.2f} cm, "
          f"RMS HE {real['he_rms_deg']:.2f} deg, delta maks {real['steer_max_deg']:.1f} deg")
    for r in sorted(res, key=lambda r: (r["hyp"], r["d"])):
        p, t, s = r["params"], r["terms"], r["sim"]
        print(f"  {r['hyp']} d={r['d']} J={r['J']:.2f} [delta {t['delta']:.2f} cte {t['cte']:.2f} he {t['he']:.2f} end {t['end']:.2f}] "
              f"gL={p['gL']:.3f} gR={p['gR']:.3f} s_off={p.get('s_off', 0):+.3f} cv={p.get('cv', 1):.3f} | sim CTE {s['cte_rms_cm']:.2f} "
              f"HE {s['he_rms_deg']:.2f} | roda pada +/-25: {r['wheel_at_25']['left_deg']:.1f} / {r['wheel_at_25']['right_deg']:.1f} deg")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["a", "b", "c", "all", "report", "servo"])
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--procs", type=int, default=None)
    ap.add_argument("--models", default=",".join(MODELS), help="model tahap A (dipisah koma)")
    ap.add_argument("--delays", default="0,1,2,3,4")
    ap.add_argument("--modes", default="photo,uniform")
    ap.add_argument("--select", default=None,
                    help="pilih model akhir 'NAMA:MODE:D' (default: J terkecil). Disimpan sebagai best_a")
    a = ap.parse_args()
    if a.stage == "servo":
        stage_servo(procs=a.procs)
        return
    os.makedirs(a.out, exist_ok=True)
    fp = os.path.join(a.out, "fit.json")
    fit = json.load(open(fp)) if os.path.exists(fp) else {}
    real = real_data()
    fit["real"] = dict(kak=kak_metrics_real(real), noise=noise_stats(real["cte"], real["he"], real["lock"]),
                       s_end=float(real_dist(real)[-1]), stop_row=int(real["stop_row"]))
    if a.stage in ("a", "all"):
        res = stage_a(models=a.models.split(","), delays=[int(x) for x in a.delays.split(",")],
                      modes=a.modes.split(","), procs=a.procs)
        key = lambda r: (r["name"], r["mode"], r["d"])       # noqa: E731
        new = {key(r) for r in res}
        fit["stage_a"] = [r for r in fit.get("stage_a", []) if key(r) not in new] + res
        for r in sorted(res, key=key):
            p, t = r["params"], r["terms"]
            print(f"{r['name']:18s} {r['mode']:7s} d={r['d']} J={r['J']:.2f} [delta {t['delta']:.2f} cte {t['cte']:.2f} "
                  f"he {t['he']:.2f} end {t['end']:.2f}] gL={p['gL']:.2f} gR={p['gR']:.2f} "
                  f"s_off={p.get('s_off', 0):+.3f} cv={p.get('cv', 1):.3f} | sim RMS {r['sim']['cte_rms_cm']:.2f} cm")
    if a.select or (a.stage in ("a", "all") and "best_a" not in fit):
        if a.select:
            n, m, d = a.select.split(":")
            fit["best_a"] = next(r for r in fit["stage_a"] if (r["name"], r["mode"], r["d"]) == (n, m, int(d)))
        else:
            fit["best_a"] = min(fit["stage_a"], key=lambda r: r["J"])
    if a.stage in ("a", "all") or a.select:
        json.dump(fit, open(fp, "w"), indent=1)
    if a.stage in ("b", "all"):
        best = fit["best_a"]
        fit["stage_b"] = stage_b(best["params"], best["mode"], procs=a.procs)
        json.dump(fit, open(fp, "w"), indent=1)
    if a.stage in ("c", "all"):
        fit = stage_c(fit, a.out, procs=a.procs)
        json.dump(fit, open(fp, "w"), indent=1)
    print(json.dumps({k: fit[k] for k in fit if k not in ("stage_a",)}, indent=1)[:4000])


if __name__ == "__main__":
    main()

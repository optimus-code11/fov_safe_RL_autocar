"""Kalibrasi noise detektor simulator terhadap uji mobil 7/9 Des 2026 (data_real/data/real/car_runs_20261209).

  python noise_calib.py real                                  # statistik log nyata (Stanley, CAPS, opt_a)
  python noise_calib.py sim --tag car                         # Stanley k=1 (PiStanley) di lintasan nyata, preset car
  python noise_calib.py sim --tag n2 --preset car --set noise_pos=0.004 he_jump_prob=0.3
  python noise_calib.py compare                               # tabel real vs semua tag sim -> results/car/noise_dec/

Metrik jendela 0.5-9 s (lurus + belokan pertama) = PERSIS tools/metrik_jendela_0_9s.py (lock >= 90 % di jendela):
  sd_dHE / sd_dCTE: std beda per frame HE [deg] / CTE [cm] untuk pasangan frame yang dua-duanya lock,
  dd_dHE / dd_dCTE: regresi d(delta_cmd) [deg] pada (dHE, dCTE) -> gain per frame, R2, laju setir, dst.
Metrik seluruh run (bagian bergerak, sebelum mobil diangkat: v_meas > 0.5 m/s):
  lock %, drop/s (transisi lock -> hilang per detik), burst hilang 1 / 2-3 / 4-7 frame (fraksi),
  lompatan |dHE| > 10 deg per detik, p99 |dHE|, |dHE| maks.
Log mobil HANYA dipakai untuk kalibrasi simulator (tidak untuk training).
"""
import argparse
import csv
import glob
import json
import os

import numpy as np

OUT = "results/car/noise_dec"
LOGS = "data_real/data/real/car_runs_20261209/logs"
T0, T1 = 0.5, 9.0
JUMP_DEG = 10.0
V_REAL = 0.11


# ----------------------------------------------------------------------------- statistik (real dan sim)
def window_stats(t, lock, cte, he, dcmd, dsent, dt):
    """Sama dengan tools/metrik_jendela_0_9s.py. t mulai 0 saat armed; cte [m], he/dcmd/dsent [rad], dt [s]."""
    w = (t >= T0) & (t <= T1)
    lk, cte, he, dc, ds, dt = lock[w], cte[w], he[w], np.degrees(dcmd[w]), np.degrees(dsent[w]), dt[w]
    L = lk[1:] & lk[:-1]
    ddc = np.diff(dc)[L]
    dhe = np.degrees(np.diff(he))[L]
    dcte = 100 * np.diff(cte)[L]
    X = np.c_[dhe, dcte]
    coef, *_ = np.linalg.lstsq(X, ddc, rcond=None)
    pred = X @ coef
    r2 = 1 - ((ddc - pred) ** 2).sum() / max(((ddc - ddc.mean()) ** 2).sum(), 1e-12)
    rate = np.abs(np.diff(ds)) / dt[1:]
    st = np.diff(ds)
    st = st[np.abs(st) > 0.3]
    rev = (np.sign(st[1:]) != np.sign(st[:-1])).sum() / (T1 - T0)
    x = ds - ds.mean()
    f = np.fft.rfftfreq(len(x), np.median(dt))
    P = np.abs(np.fft.rfft(x)) ** 2
    hf = P[f > 1].sum() / max(P[f > 0].sum(), 1e-12)
    return dict(lock_win=float(lk.mean()), cte_rms_cm=float(100 * np.sqrt(np.mean(cte[lk] ** 2))),
                he_rms_deg=float(np.degrees(np.sqrt(np.mean(he[lk] ** 2)))), d_rms_deg=float(np.sqrt(np.mean(ds ** 2))),
                rate_deg_s=float(rate.mean()), rev_s=float(rev), hf_pct=float(100 * hf),
                sd_dHE=float(np.std(dhe)), sd_dCTE=float(np.std(dcte)), dd_dHE=float(coef[0]), dd_dCTE=float(coef[1]),
                sd_ddelta=float(np.std(ddc)), r2=float(r2))


def run_stats(dt, lock, he):
    """Lock putus-sambung & lompatan HE pada bagian bergerak (frame berurutan; T = jumlah dt)."""
    T = max(float(np.sum(dt)), 1e-6)
    lost = ~lock
    bursts, c = [], 0
    for x in lost:
        if x:
            c += 1
        elif c:
            bursts.append(c)
            c = 0
    if c:
        bursts.append(c)
    b = np.array(bursts) if bursts else np.zeros(0)
    nb = max(len(b), 1)
    L = lock[1:] & lock[:-1]
    adhe = np.abs(np.degrees(np.diff(he)))[L]
    return dict(lock_pct=float(100 * lock.mean()), drops_s=float(len(b) / T),
                burst_1=float((b == 1).sum() / nb), burst_2_3=float(((b >= 2) & (b <= 3)).sum() / nb),
                burst_4p=float((b >= 4).sum() / nb), jumps_s=float((adhe > JUMP_DEG).sum() / T),
                dhe_p99=float(np.percentile(adhe, 99)) if adhe.size else np.nan,
                dhe_max=float(adhe.max()) if adhe.size else np.nan, T_s=float(T))


# ----------------------------------------------------------------------------- log nyata
def load_real(d):
    r = [x for x in csv.DictReader(open(os.path.join(d, "log.csv"))) if x["armed"] == "1"]
    if not r or not any(float(x["v_cmd_mps"]) > 0 for x in r):
        return None

    def g(k):
        return np.array([float(x[k]) if x[k] != "" else np.nan for x in r])

    a = dict(t=g("t") - float(r[0]["t"]), dt=g("dt"), lock=g("has_lock") == 1, cte=g("cte_m"), he=g("he_rad"),
             dcmd=g("delta_cmd_rad"), dsent=g("delta_sent_rad"), vcmd=g("v_cmd_mps"), vmeas=np.nan_to_num(g("v_meas_mps")))
    # v_meas = encoder MENTAH (~4.3x terlalu besar, sangat bising: p99 ~1.7 saat jalan normal). Median 1 s:
    # ~0.4-0.5 saat jalan, ~0 saat berhenti (lock hilang >= 8 frame / macet), > 0.9 saat roda berputar bebas (diangkat).
    from scipy.ndimage import median_filter
    vm = median_filter(a["vmeas"], 31, mode="nearest")
    lift = np.flatnonzero(vm > 0.9)
    end = lift[0] if lift.size else len(a["t"])
    a["moving"] = (a["vcmd"] > 0) & (vm > 0.15) & (np.arange(len(vm)) < end)
    return a


def controller_of(name):
    for k in ("stanley", "caps_s5", "opt_a_s2"):
        if k in name:
            return k
    return "?"


def real(_):
    rows = []
    import re
    for d in sorted(glob.glob(os.path.join(LOGS, "*"))):
        name = os.path.basename(d)
        if not re.search(r"_R\d", name):                    # hanya run uji R1/R2/R2b (bukan cek_*/vid_*)
            continue
        a = load_real(d)
        if a is None:
            continue
        ws = window_stats(a["t"], a["lock"], a["cte"], a["he"], a["dcmd"], a["dsent"], a["dt"])
        mv = a["moving"]
        rs = run_stats(a["dt"][mv], a["lock"][mv], a["he"][mv])
        # berhenti karena lock hilang >= 8 frame (go = lost < 8 di stanley_field.py; mobil jalan lagi bila lock kembali).
        # Di simulator kejadian ini = episode GAGAL. Dihitung sampai mobil diangkat.
        lost, stops, end = 0, 0, int(np.flatnonzero(mv)[-1]) + 1 if mv.any() else 0
        for x in a["lock"][:end]:
            lost = 0 if x else lost + 1
            stops += lost == 8
        rows.append(dict(run=name, ctl=controller_of(name), day=name[:8], **ws, **rs, stops=stops,
                         failed=float(stops > 0)))          # definisi simulator: lock hilang >= 8 frame = gagal
    os.makedirs(OUT, exist_ok=True)
    json.dump(rows, open(f"{OUT}/real_stats.json", "w"), indent=1)
    _print(rows, "run")


# ----------------------------------------------------------------------------- sim
def sim_episode(args):
    preset, kw, seed, k = args
    from car_env import PiStanley, run_car_episode
    from config import PRESETS
    from optionB import PERIOD, TRACK
    from validate_car import real_track_env
    cfg = PRESETS[preset](**dict(dict(dash_period=PERIOD), **kw))
    env = real_track_env(cfg, track_mode=TRACK, v_override=V_REAL)
    lg = run_car_episode(env, PiStanley(k=k), seed=seed)
    return sim_stats(lg)


def sim_stats(lg):
    """Log run_car_episode -> statistik, dijajarkan seperti baris log Pi: pengukuran frame i (indeks i log sim) dengan
    perintah yang dihitung DARI pengukuran itu (delta_cmd / delta_sent di indeks i+1 log sim)."""
    t = lg["t"][:-1]
    dt = np.r_[1 / 30, np.diff(t)]
    lock = lg["has_lock"][:-1] > 0.5
    a = dict(t=t, dt=dt, lock=lock, cte=lg["cte_meas"][:-1], he=lg["he_meas"][:-1], dcmd=lg["delta_cmd"][1:],
             dsent=lg["delta_sent"][1:])
    ws = window_stats(a["t"], a["lock"], a["cte"], a["he"], a["dcmd"], a["dsent"], a["dt"])
    mv = lg["v"][:-1] > 0.03                                 # setara median encoder > 0.15 (skala 0.233)
    rs = run_stats(dt[mv], lock[mv], a["he"][mv])
    st = lg["stopped"] > 0.5 if "stopped" in lg else np.zeros(len(t) + 1, bool)
    stops = int(np.sum(st[1:] & ~st[:-1]))                  # mulai diam (lost_mode="resume"); 0 untuk mode "fail"
    return dict(**ws, **rs, stops=stops, reached=bool(lg["reached"]), failed=bool(lg["failed"]))


def parse_set(items):
    kw = {}
    for it in items or []:
        k, v = it.split("=", 1)
        try:
            kw[k] = json.loads(v)
        except json.JSONDecodeError:
            kw[k] = v
        if isinstance(kw[k], list):
            kw[k] = tuple(kw[k])
    return kw


def sim(a):
    from multiprocessing import Pool
    kw = parse_set(a.set)
    jobs = [(a.preset, kw, 1000 + s, a.k) for s in range(a.seeds)]
    with Pool(a.procs or os.cpu_count()) as p:
        rows = p.map(sim_episode, jobs)
    os.makedirs(OUT, exist_ok=True)
    res = dict(tag=a.tag, preset=a.preset, set=kw, k=a.k, seeds=a.seeds, rows=rows,
               mean={m: float(np.nanmean([r[m] for r in rows])) for m in rows[0]},
               std={m: float(np.nanstd([r[m] for r in rows])) for m in rows[0]})
    json.dump(res, open(f"{OUT}/sim_{a.tag}.json", "w"), indent=1)
    _print([dict(run=f"sim {a.tag} (mean {a.seeds})", **res["mean"])], "run")


# ----------------------------------------------------------------------------- langkah 2: Stanley sim == Pi
def stanley_check(_):
    """PiStanley (sim) memakai speed_profile + stanley_steer dari pi_code. Uji: rumus itu pada (cte, he) log Stanley nyata
    == delta_cmd_rad yang dikirim Pi (frame lock), dengan controller dari config_used.yaml run itu."""
    import re
    import yaml
    from car_env import pi_controllers
    pi = pi_controllers()
    out = []
    for d in sorted(glob.glob(os.path.join(LOGS, "*stanley*"))):
        c = yaml.safe_load(open(os.path.join(d, "config_used.yaml")))["controller"]
        r = [x for x in csv.DictReader(open(os.path.join(d, "log.csv"))) if x["has_lock"] == "1"]
        if not r:
            continue
        cte = np.array([float(x["cte_m"]) for x in r])
        he = np.array([float(x["he_rad"]) for x in r])
        dc = np.array([float(x["delta_cmd_rad"]) for x in r])
        v_ref = np.array([pi.speed_profile(a, b, c) for a, b in zip(cte, he)])
        dp = np.array([pi.stanley_steer(a, b, v, c["k"], c["k_soft"], c["heading_gain"]) for a, b, v in zip(cte, he, v_ref)])
        d011 = np.array([pi.stanley_steer(a, b, 0.11, c["k"], c["k_soft"], c["heading_gain"]) for a, b in zip(cte, he)])
        out.append(dict(run=os.path.basename(d), n=len(r), max_err_deg=float(np.degrees(np.abs(dp - dc).max())),
                        max_err_v011_deg=float(np.degrees(np.abs(d011 - dc).max())),
                        v_ref_med=float(np.median(v_ref)), v_ref_p10_p90=[float(x) for x in np.percentile(v_ref, [10, 90])]))
    # gain statis Stanley-Pi (he = 0) di sim: d delta / d cte pada cte = +-2 cm
    from config import CarConfig
    c = dict(CarConfig().pi_controller)
    g = {f"{x:+.3f}": float(np.degrees(pi.stanley_steer(x, 0.0, pi.speed_profile(x, 0.0, c), c["k"], c["k_soft"],
                                                         c["heading_gain"]))) for x in (-0.025, -0.02, 0.02)}
    res = dict(rows=out, sim_pi_controller=c, static_deg=g)
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(f"{OUT}/stanley_check.json", "w"), indent=1)
    for o in out:
        print(f"{o['run'][:40]:40s} n={o['n']:4d}  max|rumus speed_profile - log| = {o['max_err_deg']:.2e} deg   "
              f"max|rumus v=0.11 - log| = {o['max_err_v011_deg']:.1f} deg   v_ref median {o['v_ref_med']:.3f} m/s")
    print("Stanley-Pi statis (he = 0):", {k: round(v, 2) for k, v in g.items()}, "deg")


# ----------------------------------------------------------------------------- langkah 2: J_C Stanley & batas cost
def _cost_job(args):
    preset, k, seed = args
    from car_env import CarEnv, PiStanley
    from config import PRESETS
    env = CarEnv(PRESETS[preset](he_cost_mode="quad", he_cost_ref_deg=10.0))
    ctl = PiStanley(k=k)
    env.reset(seed=70_000 + seed)                           # seed sama dengan final_opt.costs
    Jc = Jh = 0.0
    n, done, info = 0, False, {}
    while not done:
        _, _, te, tr, info = env.step_delta(float(ctl(env)))
        Jc += info["cost"]
        Jh += info["cost_he"]
        n += 1
        done = te or tr
    return dict(k=k, seed=seed, Jc=Jc, Jh=Jh / n, reached=bool(info["reached"]), failed=bool(info["failed"]), steps=n,
                path_kind=env.path_kind, stops=int(info.get("n_stops", 0)))


def costs(a, factor=0.95):
    """J_C Stanley (jumlah cost FOV/lock per episode + c_term bila gagal) di distribusi training preset; d = factor x J_C k=1.
    Sama dengan final_opt.costs, tetapi hasil ke folder baru (results/car/opt/costs_car_opt.json tidak ditimpa)."""
    from multiprocessing import Pool
    with Pool(a.procs or os.cpu_count()) as p:
        rows = p.map(_cost_job, [(a.preset, a.k, i) for i in range(a.n_ep)], chunksize=4)
    s = {m: float(np.mean([r[m] for r in rows])) for m in ("Jc", "Jh", "reached", "failed", "steps", "stops")}
    s["stops_per_ep_dist"] = np.bincount([min(r["stops"], 5) for r in rows], minlength=6).tolist()   # 0..4, >=5
    s["Jc_std"] = float(np.std([r["Jc"] for r in rows]))
    s["Jc_ok"] = float(np.mean([r["Jc"] for r in rows if not r["failed"]])) if any(not r["failed"] for r in rows) else np.nan
    res = dict(preset=a.preset, k=a.k, n_ep=a.n_ep, factor=factor, summary=s, d_L=round(s["Jc"] * factor, 2), rows=rows)
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(f"{OUT}/costs_{a.preset}.json", "w"), indent=1)
    print(f"{a.preset}: Stanley k={a.k} J_C {s['Jc']:.2f} +- {s['Jc_std']:.2f} (episode selesai: {s['Jc_ok']:.2f}), "
          f"gagal {100 * s['failed']:.0f} %, berhenti/episode {s['stops']:.2f} (dist 0..4,>=5: {s['stops_per_ep_dist']}), "
          f"J_he {s['Jh']:.3f} -> d_L = {res['d_L']}")


# ----------------------------------------------------------------------------- tabel
COLS = [("lock_win", "lockW", 100, ".0f"), ("sd_dHE", "sd_dHE", 1, ".2f"), ("sd_dCTE", "sd_dCTE", 1, ".2f"),
        ("dd_dHE", "dd/dHE", 1, ".2f"), ("dd_dCTE", "dd/dCTE", 1, ".2f"), ("r2", "R2", 1, ".2f"),
        ("cte_rms_cm", "CTE", 1, ".1f"), ("he_rms_deg", "HE", 1, ".1f"), ("rate_deg_s", "rate", 1, ".1f"),
        ("lock_pct", "lock%", 1, ".0f"), ("drops_s", "drop/s", 1, ".2f"), ("burst_1", "b1", 1, ".2f"),
        ("burst_2_3", "b2-3", 1, ".2f"), ("burst_4p", "b4+", 1, ".2f"), ("jumps_s", "jump/s", 1, ".2f"),
        ("dhe_p99", "p99dHE", 1, ".1f"), ("dhe_max", "maxdHE", 1, ".1f"), ("stops", "stop(lost>=8)", 1, ".0f"),
        ("failed", "gagal%", 100, ".0f")]


def _fmt_row(label, r):
    return f"| {label} | " + " | ".join(format(r[k] * s, f) if r.get(k) is not None and np.isfinite(r[k]) else "–"
                                        for k, _, s, f in COLS) + " |"


def _header():
    return ["| run | " + " | ".join(c[1] for c in COLS) + " |", "|---|" + "---|" * len(COLS)]


def _print(rows, key):
    print("\n".join(_header() + [_fmt_row(r[key] if key in r else "", r) for r in rows]))


def compare(_):
    real_rows = json.load(open(f"{OUT}/real_stats.json"))
    L = ["# Noise detektor: log mobil 7/9 Des 2026 vs Stanley k = 1 di simulator (lintasan nyata, 0.11 m/s)", "",
         f"Jendela {T0}-{T1} s (kolom lockW .. rate) = metrik `tools/metrik_jendela_0_9s.py`; kolom lock% .. maxdHE = seluruh "
         "bagian bergerak (sebelum mobil diangkat). Satuan: sd_dHE [deg/frame], sd_dCTE [cm/frame], dd/dHE [deg/deg], "
         "dd/dCTE [deg/cm], CTE [cm], HE [deg], rate [deg/s], jump = |dHE| > 10 deg antar frame lock.", "",
         "## Log nyata (Stanley k = 1; semua run R*)", ""] + _header()
    for r in real_rows:
        if r["ctl"] == "stanley":
            L.append(_fmt_row(r["run"][:15] + (" (lockW<90%)" if r["lock_win"] < 0.9 else ""), r))
    st9 = [r for r in real_rows if r["ctl"] == "stanley" and r["day"] == "20261209" and r["lock_win"] >= 0.9]
    if st9:
        L.append(_fmt_row("**mean 9 Des (lockW>=90%)**", {k: float(np.mean([r.get(k, np.nan) for r in st9])) for k, *_ in COLS}))
    L += ["", "## Simulator (Stanley k = 1, PiStanley = speed_profile Pi; mean atas seed noise)", ""] + _header()
    for f in sorted(glob.glob(f"{OUT}/sim_*.json"), key=os.path.getmtime):
        s = json.load(open(f))
        L.append(_fmt_row(f"{s['tag']} ({s['preset']}, {s['seeds']} seed)", s["mean"]))
        if s["set"]:
            L.append("| ↳ " + ", ".join(f"{k}={v}" for k, v in s["set"].items()) + " |" + " |" * len(COLS))
    L += ["", "## Log nyata PPO-L (pembanding)", ""] + _header()
    for r in real_rows:
        if r["ctl"] != "stanley":
            L.append(_fmt_row(f"{r['ctl']} {r['run'][:15]}" + (" (lockW<90%)" if r["lock_win"] < 0.9 else ""), r))
    open(f"{OUT}/noise_compare.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("real")
    s = sp.add_parser("sim")
    s.add_argument("--tag", required=True)
    s.add_argument("--preset", default="car")
    s.add_argument("--set", nargs="*", help="override field config, mis. noise_pos=0.004 spike_prob=0.1")
    s.add_argument("--seeds", type=int, default=20)
    s.add_argument("--k", type=float, default=1.0)
    s.add_argument("--procs", type=int)
    sp.add_parser("compare")
    sp.add_parser("stanley_check")
    s = sp.add_parser("costs")
    s.add_argument("--preset", default="car_n2")
    s.add_argument("--k", type=float, default=1.0)
    s.add_argument("--n-ep", type=int, default=300)
    s.add_argument("--procs", type=int)
    a = ap.parse_args()
    {"real": real, "sim": sim, "compare": compare, "stanley_check": stanley_check, "costs": costs}[a.cmd](a)


if __name__ == "__main__":
    main()

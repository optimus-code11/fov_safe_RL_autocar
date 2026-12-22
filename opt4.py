"""Opt4: perbaikan insentif "menyerah" Opt3. Preset car_n4 = car_n3 + alive bonus b per langkah + penalti gagal sebanding
sisa langkah, p = b + |r_Stanley| (cost TIDAK diubah). Hasil -> results/car/opt4/, run -> runs/car_n4_*.

Langkah 1 (tanpa training):
  python opt4.py calib       # r_Stanley k=1 per langkah (reward training, w_dact 100/200) di validasi car_n4 -> b, p
  python opt4.py costs       # J_C Stanley di distribusi training car_n4 -> batas cost 0.95 x J_C
  python opt4.py incentive   # policy Opt3 (12 val_best) di car_n4: apakah gagal lebih awal masih menaikkan return?
  python opt4.py togo        # uji ketat per langkah (return-to-go nyata vs gagal di t) + varian A/B (offline)
  (laporan: results/car/opt4/step1.md)

Langkah 2: bash results/car/opt4/train.sh "cs1_wd100 cs1_wd200 cs2_wd100 cs2_wd200" "1 2 3"
Langkah 3-5:
  python opt4.py val_ref     # Stanley k=1 di validasi car_n4 (150 path) -> acuan kriteria
  python opt4.py select      # gerbang gain statis + validasi SEMUA checkpoint -> val_best.pt per run (kriteria 1-5)
  python opt4.py choose      # model terpilih dari 12 val_best (validasi saja)
  python opt4.py real        # Stanley + 12 val_best di lintasan nyata (sim car_n4 = noise car_n3, 10 seed)
  python opt4.py clean       # terpilih vs caps_s5 / opt_a_s2 / Stanley di kondisi bersih (car_opt + lintasan nyata noise lama)
  python opt4.py export      # deploy/models/policy_car_n4_<nama>.npz + gerbang + test_deploy
  python opt4.py bundle      # deploy_pi/ dari deploy/
  python opt4.py report      # summary.md + gambar

Pemilihan checkpoint (urutan = prioritas; set validasi car_n4 saja):
  0. gerbang gain statis (tools/static_gain.py)
  1-4. sama dengan Opt3 (RMS CTE <= Stanley; laju setir & sd(d delta) <= 1.2 x Stanley; osilasi 0.2-1 Hz <= 2 deg;
       lock putus & berhenti per episode <= Stanley)
  5. gagal <= 3/150 DAN batas atas Wilson 95 % <= 6 %
  lalu: semua lolos > pola kriteria (urutan prioritas) > RMS CTE terkecil.

Set validasi car_n4: 150 path, seed 101000+ (baru; bukan set uji 40 path, bukan lintasan nyata, bukan log mobil).
Proses paralel maksimal 8 (--procs).
"""
import argparse
import json
import os
import time

import numpy as np

OUT = "results/car/opt4"
VAL_SEED0 = 101_000
N_VAL = 150
COST_SEED0 = 70_000            # sama dengan noise_calib.costs / final_opt.costs (distribusi training)
N_COST = 300
MAX_PROCS = 8
GAMMA = 0.99
# argumen reward training Opt3 (results/car/opt3/train.sh), sama untuk Opt4; w_dact per varian
REWARD_BASE = dict(err_norm="abs", e_ref=0.03, psi_ref_deg=10.0, w_alpha=1.0, err_source="det_clean")
WDACTS = (100.0, 200.0)
OPT3_VARIANTS = ("car_n3_cs1_wd100", "car_n3_cs1_wd200", "car_n3_cs2_wd100", "car_n3_cs2_wd200")
TARGET_STANLEY_RATE = 1.0      # reward rata-rata per langkah Stanley k=1 setelah bonus


def _pool(procs=None):
    from multiprocessing import Pool
    return Pool(min(procs or MAX_PROCS, MAX_PROCS), maxtasksperchild=40)


def reward_over(w_dact):
    return dict(REWARD_BASE, w_dact=float(w_dact))


def wd_of(ck):
    return 200.0 if "wd200" in ck else 100.0


# ----------------------------------------------------------------------------- episode dengan reward/cost per langkah
def _ep(args):
    """(spec, i, preset, over, seed0) -> ringkasan episode: R tanpa penalti gagal, C tanpa c_term, sisa langkah saat gagal."""
    spec, i, preset, over, seed0 = args
    from car_env import CarEnv, PiStanley
    from config import PRESETS
    from controllers import RLPolicy
    env = CarEnv(PRESETS[preset](**over))
    ctl = PiStanley(k=1.0) if spec == "stanley:1.0" else RLPolicy(spec)
    obs, info = env.reset(seed=seed0 + i)
    R, C = [], []
    done = False
    while not done:
        cmd = env.rl_command(ctl.act(obs)[0], getattr(ctl, "act_filter_beta", None)) if hasattr(ctl, "act") else float(ctl(env))
        obs, r, te, tr, info = env.step_delta(cmd)
        R.append(r)
        C.append(info["cost"])
        done = te or tr
    c = env.cfg
    failed = bool(info.get("failed", False))
    R, C = np.array(R), np.array(C)
    s_end = float(env.path.s[env.m["idx"]])
    n_rem = max(0.0, float(env.path.s[-1]) - s_end) / max(env.v_ss * env.dt, 1e-9)
    pen = 0.0
    if failed:
        pen = c.fail_penalty if c.fail_penalty_per_step is None else c.fail_penalty_per_step * env.fail_n_rem
    return dict(spec=spec, i=i, steps=len(R), failed=failed, reached=bool(info.get("reached", False)),
                R_sum=float(R.sum() + pen), C_sum=float(C.sum() - (c.c_term if failed else 0.0)), pen=float(pen),
                n_rem=float(n_rem), L=float(env.path.s[-1]), s_end=s_end, c_term=float(c.c_term))


def rate(rows, key):
    n = sum(r["steps"] for r in rows)
    return sum(r[key] for r in rows) / n


# ----------------------------------------------------------------------------- calib
def calib(a):
    """r_Stanley per langkah (reward training tanpa bonus, tanpa penalti gagal) di validasi car_n4. Dinamika, noise, dan path
    car_n4 = car_n3 (kenop hanya mengubah reward), jadi episodenya dijalankan dengan car_n3 + reward training."""
    out = {}
    t0 = time.time()
    with _pool(a.procs) as p:
        for wd in WDACTS:
            rows = p.map(_ep, [("stanley:1.0", i, "car_n3", reward_over(wd), VAL_SEED0) for i in range(N_VAL)], chunksize=2)
            r = rate(rows, "R_sum")
            b = TARGET_STANLEY_RATE - r
            pr = b + abs(r)
            per_ep = [x["R_sum"] / x["steps"] for x in rows]
            out[str(int(wd))] = dict(r_stanley=r, b=b, p=pr, r_ep_mean=float(np.mean(per_ep)), r_ep_sd=float(np.std(per_ep)),
                                     failed=int(sum(x["failed"] for x in rows)), n=len(rows),
                                     steps_mean=float(np.mean([x["steps"] for x in rows])))
            print(f"w_dact {wd:.0f}: r_Stanley {r:+.4f}/langkah (per episode {np.mean(per_ep):+.3f} ± {np.std(per_ep):.3f}), "
                  f"gagal {out[str(int(wd))]['failed']}/{N_VAL} -> b = {b:.4f}, p = b + |r| = {pr:.4f}")
    os.makedirs(OUT, exist_ok=True)
    json.dump(dict(val_seed0=VAL_SEED0, n_val=N_VAL, reward_base=REWARD_BASE, target=TARGET_STANLEY_RATE, per_wdact=out),
              open(f"{OUT}/calib.json", "w"), indent=1)
    print(f"calib: {time.time() - t0:.0f} s -> {OUT}/calib.json")


def knobs(wd):
    c = json.load(open(f"{OUT}/calib.json"))["per_wdact"][str(int(wd))]
    return dict(alive_bonus=round(c["b"], 4), fail_penalty_per_step=round(c["p"], 4))


def check_calib(a):
    """Cek: dengan kenop terpasang (preset car_n4), reward rata-rata per langkah Stanley di validasi ~ +1."""
    res = {}
    with _pool(a.procs) as p:
        for wd in WDACTS:
            rows = p.map(_ep, [("stanley:1.0", i, "car_n4", dict(reward_over(wd), **knobs(wd)), VAL_SEED0) for i in range(N_VAL)],
                         chunksize=2)
            res[str(int(wd))] = dict(rate_with_bonus=rate(rows, "R_sum"),
                                     rate_incl_fail_penalty=sum(r["R_sum"] - r["pen"] for r in rows) / sum(r["steps"] for r in rows))
            print(f"w_dact {wd:.0f} car_n4: reward Stanley/langkah {res[str(int(wd))]['rate_with_bonus']:+.4f} "
                  f"(termasuk penalti gagal {res[str(int(wd))]['rate_incl_fail_penalty']:+.4f})")
    d = json.load(open(f"{OUT}/calib.json"))
    d["check_car_n4"] = res
    json.dump(d, open(f"{OUT}/calib.json", "w"), indent=1)


# ----------------------------------------------------------------------------- costs
def _cost_job(args):
    preset, seed = args
    from car_env import CarEnv, PiStanley
    from config import PRESETS
    env = CarEnv(PRESETS[preset]())
    ctl = PiStanley(k=1.0)
    env.reset(seed=COST_SEED0 + seed)
    Jc, n, done, info = 0.0, 0, False, {}
    while not done:
        _, _, te, tr, info = env.step_delta(float(ctl(env)))
        Jc += info["cost"]
        n += 1
        done = te or tr
    return dict(seed=seed, Jc=Jc, failed=bool(info["failed"]), reached=bool(info["reached"]), steps=n,
                stops=int(info.get("n_stops", 0)))


def costs(a, factor=0.95):
    t0 = time.time()
    with _pool(a.procs) as p:
        rows = p.map(_cost_job, [("car_n4", i) for i in range(N_COST)], chunksize=4)
    s = {k: float(np.mean([r[k] for r in rows])) for k in ("Jc", "failed", "reached", "steps", "stops")}
    s["Jc_std"] = float(np.std([r["Jc"] for r in rows]))
    old = json.load(open("results/car/noise_dec/costs_car_n3.json"))
    same = all(abs(r["Jc"] - o["Jc"]) < 1e-9 and r["steps"] == o["steps"] for r, o in zip(rows, old["rows"]))
    res = dict(preset="car_n4", k=1.0, n_ep=N_COST, seed0=COST_SEED0, factor=factor, summary=s, d_L=round(s["Jc"] * factor, 2),
               identical_to_car_n3_per_episode=same, car_n3_d_L=old["d_L"], rows=rows)
    json.dump(res, open(f"{OUT}/costs_car_n4.json", "w"), indent=1)
    print(f"car_n4: Stanley k=1 J_C {s['Jc']:.2f} ± {s['Jc_std']:.2f}, gagal {100 * s['failed']:.1f} %, -> d_L = {res['d_L']} "
          f"(car_n3: {old['d_L']}; per episode identik: {same}) [{time.time() - t0:.0f} s]")


# ----------------------------------------------------------------------------- insentif menyerah
def incentive(a):
    """Policy Opt3 (12 val_best) + Stanley di validasi car_n4 (reward training run itu + kenop car_n4 untuk w_dact-nya).
    Untuk tiap episode gagal: return bila gagal di titik itu vs return bila melanjutkan dengan laju reward run itu sendiri
    (tanpa diskon dan dengan diskon gamma = 0.99). Juga batas umum: gagal lebih buruk bila r_run + b > -p."""
    specs =["stanley:1.0"] + [f"runs/{v}_s{s}/val_best.pt" for v in OPT3_VARIANTS for s in (1, 2, 3)]
    jobs = []
    for sp in specs:
        wds = WDACTS if sp == "stanley:1.0" else (wd_of(sp),)
        for wd in wds:
            jobs += [(sp, i, "car_n4", dict(reward_over(wd), **knobs(wd)), VAL_SEED0) for i in range(N_VAL)]
    t0 = time.time()
    with _pool(a.procs) as p:
        rows = p.map(_ep, jobs, chunksize=2)
    for r, j in zip(rows, jobs):
        r["wd"] = j[3]["w_dact"]
    lam_run = _lambdas()
    out = {}
    for sp in specs:
        for wd in (WDACTS if sp == "stanley:1.0" else (wd_of(sp),)):
            rr = [r for r in rows if r["spec"] == sp and r["wd"] == wd]
            kn = knobs(wd)
            b, pp = kn["alive_bonus"], kn["fail_penalty_per_step"]
            r_run = rate(rr, "R_sum")                        # laju reward run ini DENGAN bonus, tanpa penalti gagal
            c_run = rate(rr, "C_sum")
            lam_ = lam_run.get(sp.split("/")[1] if "/" in sp else "", 0.0)
            fails = []
            for r in rr:
                if not r["failed"]:
                    continue
                n = r["n_rem"]
                disc = (1 - GAMMA ** n) / (1 - GAMMA)
                R_fail, R_cont, R_cont_d = -pp * n, r_run * n, r_run * disc
                C_fail, C_cont = r["c_term"], c_run * n
                fails.append(dict(i=r["i"], n_rem=n, R_fail=R_fail, R_cont=R_cont, R_cont_disc=R_cont_d,
                                  gain_R=R_fail - R_cont, gain_R_disc=R_fail - R_cont_d,
                                  gain_lag=(R_fail - R_cont) - lam_ * (C_fail - C_cont)))
            key = f"{sp}|wd{int(wd)}"
            out[key] = dict(spec=sp, w_dact=wd, b=b, p=pp, r_run=r_run, c_run=c_run, threshold=-pp, lam=lam_,
                            r_run_above_threshold=bool(r_run > -pp), n=len(rr), n_failed=len(fails), fails=fails,
                            all_fail_lower_return=bool(all(f["gain_R"] < 0 and f["gain_R_disc"] < 0 for f in fails)),
                            all_fail_lower_lagrangian=bool(all(f["gain_lag"] < 0 for f in fails)))
    json.dump(dict(val_seed0=VAL_SEED0, n_val=N_VAL, gamma=GAMMA, per_spec=out), open(f"{OUT}/incentive.json", "w"), indent=1)
    print(f"incentive: {len(rows)} episode, {time.time() - t0:.0f} s")
    for k, o in out.items():
        g = [f["gain_R"] for f in o["fails"]]
        print(f"  {k:44s} r_run {o['r_run']:+7.3f} (batas -p {o['threshold']:+.2f}) gagal {o['n_failed']}/{o['n']} | "
              f"untung R menyerah maks {max(g) if g else float('nan'):+9.1f} | semua gagal menurunkan return: "
              f"{o['all_fail_lower_return']} | Lagrangian (λ={o['lam']:.2f}): {o['all_fail_lower_lagrangian']}")


def _togo_job(args):
    """Episode gagal policy Opt3 di car_n4: D(t) = G_nyata(t) - (-p x sisa_langkah(t)) per langkah, tanpa diskon dan gamma 0.99.
    variant: base = reward car_n4 apa adanya; A = reward saat diam dibatasi >= 0; B = r_k >= -p x progres_k (progres dalam
    langkah nominal), diterapkan offline pada reward tercatat (semua langkah kecuali langkah gagal). Juga reward lokal 1 s / 3 s."""
    spec, i, wd, variant = args
    from car_env import CarEnv
    from config import PRESETS
    from controllers import RLPolicy
    kn = knobs(wd)
    env = CarEnv(PRESETS["car_n4"](**reward_over(wd), **kn))
    ctl = RLPolicy(spec)
    obs, info = env.reset(seed=VAL_SEED0 + i)
    R, nrem, stp = [], [], []
    L, ds = float(env.path.s[-1]), env.v_ss * env.dt
    done = False
    while not done:
        nrem.append(max(0.0, L - float(env.path.s[env.m["idx"]])) / ds)      # sisa langkah sebelum aksi t
        stp.append(bool(env.stopped))
        obs, r, te, tr, info = env.step_delta(env.rl_command(ctl.act(obs)[0], getattr(ctl, "act_filter_beta", None)))
        R.append(r)
        done = te or tr
    R, nrem, stp = np.array(R), np.array(nrem), np.array(stp)
    p = kn["fail_penalty_per_step"]
    loc1, loc3, rmin = float(R[:-1][-30:].mean()), float(R[:-1][-90:].mean()), float(R[:-1].min())
    if variant in ("A", "B"):
        body = R[:-1].copy()
        if variant == "A":
            body = np.where(stp[:-1], np.maximum(body, 0.0), body)
        else:
            body = np.maximum(body, -p * np.maximum(0.0, nrem[:-1] - nrem[1:]))
        R = np.append(body, R[-1])
    G_und = np.cumsum(R[::-1])[::-1]
    G_d = np.zeros_like(R)
    acc = 0.0
    for k in range(len(R) - 1, -1, -1):
        acc = R[k] + GAMMA * acc
        G_d[k] = acc
    D_und, D_d = G_und + p * nrem, G_d + p * nrem
    mv = ~stp
    return dict(spec=spec, i=i, wd=wd, failed=bool(info["failed"]), r1=loc1, r3=loc3, rmin=rmin,
                mv_min_und=float(D_und[mv].min()) if mv.any() else np.nan, mv_min_d=float(D_d[mv].min()) if mv.any() else np.nan,
                mv_neg_und=int((D_und[mv] < 0).sum()), mv_neg_d=int((D_d[mv] < 0).sum()), mv_n=int(mv.sum()),
                st_neg_und=int((D_und[stp] < 0).sum()), st_n=int(stp.sum()))


def togo(a):
    inc = json.load(open(f"{OUT}/incentive.json"))["per_spec"]
    base = [(o["spec"], f["i"], o["w_dact"]) for o in inc.values() if o["spec"] != "stanley:1.0" for f in o["fails"]]
    out = {}
    for variant in ("base", "A", "B"):
        with _pool(a.procs) as p:
            rows = p.map(_togo_job, [j + (variant,) for j in base], chunksize=2)
        assert all(r["failed"] for r in rows)
        s = dict(n_episodes=len(rows), moving_steps=sum(r["mv_n"] for r in rows),
                 moving_neg_undisc=sum(r["mv_neg_und"] for r in rows), moving_neg_disc=sum(r["mv_neg_d"] for r in rows),
                 episodes_moving_neg_undisc=sum(r["mv_neg_und"] > 0 for r in rows),
                 episodes_moving_neg_disc=sum(r["mv_neg_d"] > 0 for r in rows),
                 moving_min_undisc=min(r["mv_min_und"] for r in rows), moving_min_disc=min(r["mv_min_d"] for r in rows),
                 stopped_steps=sum(r["st_n"] for r in rows), stopped_neg_undisc=sum(r["st_neg_und"] for r in rows))
        if variant == "base":
            for wd in WDACTS:
                rr = [r for r in rows if r["wd"] == wd]
                pp = knobs(wd)["fail_penalty_per_step"]
                s[f"local_wd{int(wd)}"] = dict(n=len(rr), p=pp, r1_median=float(np.median([r["r1"] for r in rr])),
                                               r1_min=min(r["r1"] for r in rr), r1_below_minus_p=sum(r["r1"] < -pp for r in rr),
                                               r3_below_minus_p=sum(r["r3"] < -pp for r in rr), step_min=min(r["rmin"] for r in rr))
        out[variant] = dict(summary=s, rows=rows)
        print(variant, {k: v for k, v in s.items() if not k.startswith("local")})
        for k, v in s.items():
            if k.startswith("local"):
                print("  ", k, v)
    json.dump(dict(gamma=GAMMA, variants=out), open(f"{OUT}/incentive_togo.json", "w"), indent=1)


# ============================================================================= langkah 3-5
VARIANTS = ("car_n4_cs1_wd100", "car_n4_cs1_wd200", "car_n4_cs2_wd100", "car_n4_cs2_wd200")
VARIANT_DESC = {"car_n4_cs1_wd100": "caps_s 1, w_dact 100", "car_n4_cs1_wd200": "caps_s 1, w_dact 200",
                "car_n4_cs2_wd100": "caps_s 2, w_dact 100", "car_n4_cs2_wd200": "caps_s 2, w_dact 200"}
SEEDS = (1, 2, 3)
FAIL_MAX_K = 3                 # kriteria 5: gagal <= 3/150 ...
WILSON_MAX = 0.06              # ... dan batas atas Wilson 95 % <= 6 %
REAL_SEEDS = tuple(range(10))
OLD_VAL_SEED0, N_OLD_VAL = 98_000, 60     # validasi car_opt (pemilihan caps_s5 / opt_a_s2), sama dengan opt3.clean
OLD_MODELS = (("caps_s5 (opt2)", "runs/car_opt2_t05s05_s5/val_best.pt"), ("opt_a_s2 (opt)", "runs/car_opt_a_s2/val_best.pt"),
              ("opt3 cs1_wd200_s1", "runs/car_n3_cs1_wd200_s1/val_best.pt"))
EXTRA_MEAN = ("drops_curve", "stops_curve", "he_curve_rms_det", "he_curve_max_det")


def ep_metrics4(lg, path):
    """opt3.ep_metrics + lock putus / berhenti yang dimulai di tikungan (|kappa| >= 1/m) + HE detektor di tikungan."""
    import opt3
    m = opt3.ep_metrics(lg, path)
    k_path = np.gradient(np.unwrap(path.heading), path.s)
    cur = np.abs(np.interp(lg["s"], path.s, k_path)) >= opt3.KAPPA_CURVE
    lock = lg["has_lock"] > 0.5
    st = lg["stopped"] > 0.5
    m["drops_curve"] = int(np.sum(lock[:-1] & ~lock[1:] & cur[1:]))
    m["stops_curve"] = int(np.sum(st[1:] & ~st[:-1] & cur[1:]))
    hd = np.degrees(np.abs(lg["he_meas"]))[cur & lock]
    m["he_curve_rms_det"] = float(np.sqrt(np.mean(hd ** 2))) if hd.size else np.nan
    m["he_curve_max_det"] = float(hd.max()) if hd.size else np.nan
    return m


def agg4(rows):
    import opt3
    s = opt3.agg(rows)
    s.update({k: float(np.nanmean([float(r[k]) for r in rows])) for k in EXTRA_MEAN})
    s["n_failed"] = int(sum(bool(r["failed"]) for r in rows))
    s["he_curve_max_geo_all"] = float(np.nanmax([r["he_curve_max_geo"] for r in rows]))
    s["he_curve_max_det_all"] = float(np.nanmax([r["he_curve_max_det"] for r in rows]))
    return s


def criteria4(s, st):
    import opt3
    c = opt3.criteria(s, st)
    k, n = s["n_failed"], s["n"]
    c["5_gagal"] = bool(k <= FAIL_MAX_K and opt3.wilson(k, n)[1] <= WILSON_MAX)
    return c


def sel_key4(s, st):
    c = criteria4(s, st)
    return (all(c.values()), tuple(c.values()), -s["cte"])


def _val_job4(args):
    """(ck, i[, preset, seed0]) -> metrik episode validasi (default car_n4, seed 101000+)."""
    ck, i = args[:2]
    preset = args[2] if len(args) > 2 else "car_n4"
    seed0 = args[3] if len(args) > 3 else VAL_SEED0
    from car_env import CarEnv, PiStanley, run_car_episode
    from config import PRESETS
    from controllers import RLPolicy
    env = CarEnv(PRESETS[preset]())
    ctl = PiStanley(k=1.0) if ck == "stanley:1.0" else RLPolicy(ck)
    lg = run_car_episode(env, ctl, seed=seed0 + i)
    return dict(ck=ck, i=i, **ep_metrics4(lg, env.path))


def _real_job4(args):
    """(spec, seed, preset) -> lintasan nyata (sim) dengan noise preset."""
    spec, seed, preset = args
    from car_env import PiStanley, run_car_episode
    from config import PRESETS
    from controllers import RLPolicy
    from optionB import PERIOD, TRACK
    from validate_car import real_track_env
    env = real_track_env(PRESETS[preset](dash_period=PERIOD), track_mode=TRACK, v_override=0.11)
    ctl = PiStanley(k=1.0) if spec == "stanley:1.0" else RLPolicy(spec)
    lg = run_car_episode(env, ctl, seed=seed)
    return dict(spec=spec, seed=seed, **ep_metrics4(lg, env.path))


def fmt4(s):
    import opt3
    k, n = s["n_failed"], s["n"]
    lo, hi = opt3.wilson(k, n)
    return (f"CTE {s['cte']:.2f} HE {s['he']:.2f} rate {s['rate']:.1f} sd_dd {s['sd_dd']:.2f} osc {s['osc_band_max']:.2f} "
            f"putus {s['drops']:.2f} (tikungan {s['drops_curve']:.2f}) berhenti {s['stops']:.2f} (tikungan {s['stops_curve']:.2f}) "
            f"gagal {k}/{n} [{100 * lo:.0f}-{100 * hi:.0f} %] HE tikungan geo rms {s['he_curve_rms_geo']:.1f} maks "
            f"{s['he_curve_max_geo_all']:.1f}")


def val_ref(a):
    t0 = time.time()
    with _pool(a.procs) as p:
        rows = p.map(_val_job4, [("stanley:1.0", i) for i in range(N_VAL)], chunksize=1)
    s = agg4(rows)
    json.dump(dict(rows=rows, agg=s), open(f"{OUT}/val_ref_stanley_k1.json", "w"), indent=1)
    print(f"Stanley k=1 validasi car_n4 ({N_VAL} path, {time.time() - t0:.0f} s): " + fmt4(s))


def _st():
    return json.load(open(f"{OUT}/val_ref_stanley_k1.json"))["agg"]


def _gate_job(ck):
    import opt3  # noqa: F401  (menambahkan tools/ ke sys.path)
    from static_gain import gate
    return ck, gate(ck)


def _it(ck, h):
    b = os.path.basename(ck)
    return int(b[5:9]) if b.startswith("ckpt_") else (h[-1]["iter"] if b == "last.pt" else None)


def select(a):
    """Gerbang + validasi SEMUA checkpoint tiap run (yang tidak lolos gerbang juga, untuk grafik gagal per checkpoint);
    val_best dipilih hanya dari yang lolos gerbang. Hasil per run ditulis segera (bisa dilanjutkan bila terhenti)."""
    import glob
    import shutil
    st = _st()
    for v in (a.runs or VARIANTS):
        p = f"{OUT}/val_select_{v}.json"
        rep = json.load(open(p)) if os.path.exists(p) else dict(stanley_k1=st)
        for s in SEEDS:
            d = f"runs/{v}_s{s}"
            if f"s{s}" in rep or not os.path.exists(f"{d}/last.pt"):
                continue
            cks = [c.replace("\\", "/") for c in sorted(glob.glob(f"{d}/ckpt_*.pt"))] + [f"{d}/best.pt", f"{d}/last.pt"]
            t0 = time.time()
            with _pool(a.procs) as pool:
                gates = dict(pool.map(_gate_job, cks))
                rows = pool.map(_val_job4, [(ck, i) for ck in cks for i in range(N_VAL)], chunksize=2)
            sc = {ck: agg4([x for x in rows if x["ck"] == ck]) for ck in cks}
            ok = [c for c in cks if gates[c]["passed"]]
            chosen = max(ok, key=lambda c: sel_key4(sc[c], st)) if ok else None
            if chosen:
                shutil.copyfile(chosen, f"{d}/val_best.pt")
            h = json.load(open(f"{d}/history.json"))
            rep[f"s{s}"] = dict(gates={c: dict(passed=g["passed"], max_ratio=g["max_ratio"], max_creep=g["max_creep"])
                                       for c, g in gates.items()},
                                scores=sc, it={c: _it(c, h) for c in cks}, chosen=chosen,
                                criteria={c: criteria4(sc[c], st) for c in cks})
            json.dump(rep, open(p, "w"), indent=1)
            msg = (f"{os.path.basename(chosen)} kriteria "
                   f"{''.join('1' if x else '0' for x in criteria4(sc[chosen], st).values())} | " + fmt4(sc[chosen])) \
                if chosen else "TIDAK ADA checkpoint lolos gerbang"
            print(f"{d}: gerbang {len(ok)}/{len(cks)}, {time.time() - t0:.0f} s -> {msg}", flush=True)


def _all_val_best():
    out = []
    for v in VARIANTS:
        p = f"{OUT}/val_select_{v}.json"
        if not os.path.exists(p):
            continue
        d = json.load(open(p))
        for s in SEEDS:
            r = d.get(f"s{s}")
            if r and r["chosen"]:
                out.append(dict(variant=v, seed=s, ck=r["chosen"], val=r["scores"][r["chosen"]], crit=r["criteria"][r["chosen"]]))
    return out


def choose(_):
    st = _st()
    vb = _all_val_best()
    best = max(vb, key=lambda x: sel_key4(x["val"], st))
    name = f"{best['variant'].replace('car_n4_', '')}_s{best['seed']}"
    json.dump(dict(chosen=best, name=name, all=vb, rule="sel_key4 (kriteria 1-5 validasi car_n4)"),
              open(f"{OUT}/chosen.json", "w"), indent=1)
    print(f"terpilih: {name} ({best['ck']}) kriteria {best['crit']} | " + fmt4(best["val"]))
    for x in vb:
        print(f"  {x['variant']}_s{x['seed']:d} {os.path.basename(x['ck']):14s} "
              f"{''.join('1' if q else '0' for q in x['crit'].values())} | " + fmt4(x["val"]))


def real(a):
    specs = ["stanley:1.0"] + [os.path.dirname(x["ck"]) + "/val_best.pt" for x in _all_val_best()]
    t0 = time.time()
    with _pool(a.procs) as p:
        rows = p.map(_real_job4, [(sp, s, "car_n4") for sp in specs for s in REAL_SEEDS], chunksize=1)
    per = {sp: agg4([r for r in rows if r["spec"] == sp]) for sp in specs}
    json.dump(dict(per_spec=per, rows=rows, seeds=REAL_SEEDS, preset="car_n4"), open(f"{OUT}/real_eval.json", "w"), indent=1)
    print(f"lintasan nyata (sim car_n4): {len(rows)} episode, {time.time() - t0:.0f} s")
    for sp, s in per.items():
        print(f"  {sp:40s} " + fmt4(s))


def clean(a):
    ch = json.load(open(f"{OUT}/chosen.json"))
    specs = [("Stanley k=1", "stanley:1.0")] + list(OLD_MODELS) + \
            [(f"opt4 {ch['name']} (terpilih)", os.path.dirname(ch["chosen"]["ck"]) + "/val_best.pt")]
    t0 = time.time()
    with _pool(a.procs) as p:
        val = p.map(_val_job4, [(sp, i, "car_opt", OLD_VAL_SEED0) for _, sp in specs for i in range(N_OLD_VAL)], chunksize=2)
        rr = p.map(_real_job4, [(sp, s, "car_train") for _, sp in specs for s in REAL_SEEDS], chunksize=1)
    res = {lab: dict(spec=sp, val_car_opt=agg4([r for r in val if r["ck"] == sp]),
                     real_old_noise=agg4([r for r in rr if r["spec"] == sp])) for lab, sp in specs}
    json.dump(res, open(f"{OUT}/clean_eval.json", "w"), indent=1)
    print(f"kondisi bersih: {len(val) + len(rr)} episode, {time.time() - t0:.0f} s")
    for lab, x in res.items():
        print(f"  {lab:28s} val car_opt : " + fmt4(x["val_car_opt"]))
        print(f"  {'':28s} nyata lama  : " + fmt4(x["real_old_noise"]))


def export(_):
    import subprocess
    import sys
    import opt3  # noqa: F401
    from export_policy_npz import export as ex
    from static_gain import gate
    ch = json.load(open(f"{OUT}/chosen.json"))
    ck = os.path.dirname(ch["chosen"]["ck"]) + "/val_best.pt"
    out = f"deploy/models/policy_car_n4_{ch['name']}.npz"
    if os.path.exists(out):
        raise SystemExit(f"{out} sudah ada (tidak ditimpa)")
    ex(ck, out)
    g = gate(out)
    td = subprocess.run([sys.executable, "tests/test_deploy.py", "--ckpt", ck], capture_output=True, text=True)
    last = [ln for ln in td.stdout.splitlines() if ln.strip()]
    res = dict(ckpt=ck, ckpt_src=ch["chosen"]["ck"], npz=out, gate=g, test_deploy=last[-3:],
               test_deploy_ok=td.returncode == 0 and "[OK]" in td.stdout)
    json.dump(res, open(f"{OUT}/export.json", "w"), indent=1)
    print(f"-> {out}; gerbang {'LOLOS' if g['passed'] else 'TIDAK'} (rasio {g['max_ratio']:.2f}, rayapan {g['max_creep']:.2f}); "
          f"test_deploy: {last[-3:]}")


def bundle(_):
    """deploy_pi/ = salinan file deploy/ yang dibutuhkan Pi + 3 model (README ditulis terpisah)."""
    import shutil
    ch = json.load(open(f"{OUT}/chosen.json"))
    dst = "deploy_pi"
    if os.path.exists(dst):
        raise SystemExit(f"{dst}/ sudah ada (tidak ditimpa)")
    os.makedirs(f"{dst}/models")
    files = ["stanley_field_rl.patch", "stanley_field_rl_reset.patch", "pi_patch_rl_roi_delay.patch", "stanley_field.py",
             "lane_detector.py", "rl_steer.py", "lane_obs.py"]
    for f in files:
        shutil.copy2(f"deploy/{f}", f"{dst}/{f}")
    models = [f"policy_car_n4_{ch['name']}.npz", "policy_car_opt2_caps_s5.npz", "policy_car_opt_a_s2.npz"]
    for m in models:
        shutil.copy2(f"deploy/models/{m}", f"{dst}/models/{m}")
    print(f"-> {dst}/: {files} + models {models}")


# ----------------------------------------------------------------------------- gambar
def plot_ckpt_compare(path_png):
    """Tingkat gagal validasi per checkpoint dan λ per iterasi: Opt3 (car_n3, 60 ep, seed 99000+) vs Opt4 (car_n4, 150 ep)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import opt3
    cv3 = json.load(open("results/car/opt3/ckpt_val.json"))
    st3 = json.load(open("results/car/opt3/val_ref_stanley_k1.json"))["agg"]
    st4 = _st()
    fig, ax = plt.subplots(2, 2, figsize=(15, 9), sharex=True)
    ls = {1: "-", 2: "--", 3: ":"}
    for j, (lab, vars_, getser, st) in enumerate((
            ("Opt3 (car_n3)", opt3.VARIANTS, lambda run: [(z[0], z[1]["failed"]) for z in opt3._ckpt_series(run, cv3)[0]], st3),
            ("Opt4 (car_n4)", VARIANTS, _ser4, st4))):
        for vi, v in enumerate(vars_):
            for s in SEEDS:
                run = f"{v}_s{s}"
                if not os.path.exists(f"runs/{run}/history.json"):
                    continue
                try:
                    ser = getser(run)
                except KeyError:
                    ser = []
                if ser:
                    it, f = zip(*ser)
                    ax[0, j].plot(it, 100 * np.array(f), ls[s], c=f"C{vi}", lw=1.0, marker="o", ms=2.5,
                                  label=f"{v.split('_', 2)[2]} s{s}")
                h = json.load(open(f"runs/{run}/history.json"))
                ax[1, j].plot([r["iter"] for r in h], [r["lam"] for r in h], ls[s], c=f"C{vi}", lw=0.8)
        ax[0, j].axhline(100 * st["failed"], c="k", lw=1.0, label="Stanley k=1")
        ax[0, j].set_title(f"{lab}: gagal validasi per checkpoint", fontsize=10)
        ax[1, j].set_title(f"{lab}: λ per iterasi", fontsize=10)
        ax[1, j].set_xlabel("iterasi")
        for a_ in ax[:, j]:
            a_.grid(alpha=0.3)
    ax[0, 0].set_ylabel("gagal [%]")
    ax[1, 0].set_ylabel("λ")
    ax[0, 1].axhline(100 * FAIL_MAX_K / N_VAL, c="g", ls=":", lw=1.0, label=f"batas kriteria 5 ({FAIL_MAX_K}/{N_VAL})")
    ax[0, 0].legend(fontsize=6, ncol=2)
    ax[0, 1].legend(fontsize=6, ncol=2)
    ymax = max(a_.get_ylim()[1] for a_ in ax[0])
    for a_ in ax[0]:
        a_.set_ylim(-2, ymax)
    ymax = max(a_.get_ylim()[1] for a_ in ax[1])
    for a_ in ax[1]:
        a_.set_ylim(0, ymax)
    fig.suptitle("Gagal per checkpoint (Opt3: validasi car_n3 60 episode; Opt4: validasi car_n4 150 episode, set berbeda) dan λ",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path_png, dpi=110)


def _ser4(run):
    v = run.rsplit("_s", 1)[0]
    s = int(run.rsplit("_s", 1)[1])
    r = json.load(open(f"{OUT}/val_select_{v}.json"))[f"s{s}"]
    return sorted((it, r["scores"][c]["failed"]) for c, it in r["it"].items() if it is not None)


def _lambdas():
    """λ rata-rata 25 % iterasi terakhir tiap run Opt3 (history.json)."""
    out = {}
    for v in OPT3_VARIANTS:
        for s in (1, 2, 3):
            h = json.load(open(f"runs/{v}_s{s}/history.json"))
            tail = h[int(0.75 * len(h)):]
            out[f"{v}_s{s}"] = float(np.mean([r["lam"] for r in tail]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["calib", "check_calib", "costs", "incentive", "togo", "val_ref", "select", "choose",
                                     "real", "clean", "export", "bundle", "plot"])
    ap.add_argument("--procs", type=int, default=MAX_PROCS)
    ap.add_argument("--runs", nargs="*", default=None)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.what == "plot":
        plot_ckpt_compare(f"{OUT}/gagal_lambda_per_ckpt_opt3_vs_opt4.png")
        import opt3
        ch = json.load(open(f"{OUT}/chosen.json"))
        opt3.plot_traces(os.path.dirname(ch["chosen"]["ck"]) + "/val_best.pt", f"{OUT}/lintasan_nyata_cte_he_delta.png")
        return
    {"calib": calib, "check_calib": check_calib, "costs": costs, "incentive": incentive, "togo": togo, "val_ref": val_ref,
     "select": select, "choose": choose, "real": real, "clean": clean, "export": export, "bundle": bundle}[a.what](a)


if __name__ == "__main__":
    main()

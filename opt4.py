"""Opt4: perbaikan insentif "menyerah" Opt3. Preset car_n4 = car_n3 + alive bonus b per langkah + penalti gagal sebanding
sisa langkah, p = b + |r_Stanley| (cost TIDAK diubah). Hasil -> results/car/opt4/, run -> runs/car_n4_*.

Langkah 1 (tanpa training):
  python opt4.py calib       # r_Stanley k=1 per langkah (reward training, w_dact 100/200) di validasi car_n4 -> b, p
  python opt4.py costs       # J_C Stanley di distribusi training car_n4 -> batas cost 0.95 x J_C
  python opt4.py incentive   # policy Opt3 (12 val_best) di car_n4: apakah gagal lebih awal masih menaikkan return?
  python opt4.py step1       # results/car/opt4/step1.md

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
    ap.add_argument("what", choices=["calib", "check_calib", "costs", "incentive"])
    ap.add_argument("--procs", type=int, default=MAX_PROCS)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    {"calib": calib, "check_calib": check_calib, "costs": costs, "incentive": incentive}[a.what](a)


if __name__ == "__main__":
    main()

"""Analisis lanjutan preset car (hasil di results/car/feasible/, tidak menimpa hasil lain).

  python analysis_car_feasible.py sweep     # Stanley k-sweep di lintasan nyata (noise, v 0.11/0.20/0.30) vs PPO-L
  python analysis_car_feasible.py costs     # J_C (lock-loss) & J_E (|ct| >= 4 cm) di path acak training
  python analysis_car_feasible.py training --runs car_v2abs_feas   # konvergensi lambda & pemenuhan batas
  python analysis_car_feasible.py evalrl --runs car_v2abs_feas     # metrik KAK lintasan nyata, rata-rata 3 seed

Cost dihitung PERSIS seperti saat training (info["cost"], info["cost_e"] dijumlah per episode; episode gagal
menambah c_term = 20 ke J_C), dengan kontroler deterministik.
"""
import argparse
import json
import os
import time

import numpy as np

OUT = "results/car/feasible"
KS = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0)
SPEEDS = (0.11, 0.20, 0.30)
NOISE_SEEDS = (0, 1, 2, 3, 4)


# ----------------------------------------------------------------------------- 1. sapuan k
def _real_job(args):
    from evaluate_car import _eval_job
    return _eval_job(args)


def rl_rows_from_existing(prefixes, path="results/car/kak_eval.json"):
    """Baris PPO-L (dengan noise) dari evaluasi sebelumnya: per seed training rata-rata atas seed noise."""
    d = json.load(open(path))
    out = {}
    for r in d["rows"]:
        if r["spec"][0] != "rl" or not r["noise"]:
            continue
        pre = next((p for p in prefixes if f"{p}_s" in r["spec"][1].replace("\\", "/")), None)
        if pre is None:
            continue
        out.setdefault((pre, r["v"], r["spec"][1]), []).append(r)
    agg = {}
    for (pre, v, ck), rs in out.items():
        agg.setdefault((pre, v), []).append({k: float(np.mean([x[k] for x in rs]))
                                             for k in ("cte_rms_cm", "steer_maks_deg", "osc_amp_deg_>1Hz", "lock_%", "selesai")})
    return agg


def sweep_extra(out, ks, procs=None):
    """Sapuan tambahan di luar rentang yang diminta (file terpisah)."""
    from multiprocessing import Pool
    jobs = [(f"Stanley k={k}", ("stanley", float(k)), v, True, s) for k in ks for v in SPEEDS for s in NOISE_SEEDS]
    with Pool(procs or os.cpu_count()) as pool:
        rows = pool.map(_real_job, jobs, chunksize=2)
    ext = {}
    for k in ks:
        for v in SPEEDS:
            rs = [r for r in rows if r["spec"][1] == float(k) and r["v"] == v]
            ext[f"{k}|{v}"] = {m: (float(np.mean([r[m] for r in rs])), float(np.std([r[m] for r in rs])))
                               for m in ("cte_rms_cm", "steer_maks_deg", "osc_amp_deg_>1Hz", "lock_%", "selesai", "kak_lulus")}
            e = ext[f"{k}|{v}"]
            print(f"k={k} v={v}: CTE {e['cte_rms_cm'][0]:.2f}±{e['cte_rms_cm'][1]:.2f} dmax {e['steer_maks_deg'][0]:.1f} "
                  f"osc {e['osc_amp_deg_>1Hz'][0]:.2f} lock {e['lock_%'][0]:.1f} selesai {e['selesai'][0]:.2f} KAK {e['kak_lulus'][0]:.2f}")
    json.dump(ext, open(os.path.join(out, "stanley_sweep_extra.json"), "w"), indent=1)


def sweep(out, procs=None):
    from multiprocessing import Pool
    jobs = [(f"Stanley k={k}", ("stanley", float(k)), v, True, s) for k in KS for v in SPEEDS for s in NOISE_SEEDS]
    t0 = time.time()
    with Pool(procs or os.cpu_count()) as pool:
        rows = pool.map(_real_job, jobs, chunksize=2)
    print(f"sapuan: {len(jobs)} episode, {time.time() - t0:.0f} s")
    res = {}
    for k in KS:
        for v in SPEEDS:
            rs = [r for r in rows if r["spec"][1] == float(k) and r["v"] == v]
            res[f"{k}|{v}"] = {m: (float(np.mean([r[m] for r in rs])), float(np.std([r[m] for r in rs])))
                               for m in ("cte_rms_cm", "steer_maks_deg", "osc_amp_deg_>1Hz", "lock_%", "selesai", "kak_lulus")}
    rl = rl_rows_from_existing(["car_v2", "car_v2abs"])
    rl_s = {f"{p}|{v}": {m: (float(np.mean([g[m] for g in gs])), float(np.std([g[m] for g in gs])), len(gs))
                         for m in gs[0]} for (p, v), gs in rl.items()}
    # Stanley terbaik: RMS CTE rata-rata 3 kecepatan terkecil, dengan syarat semua run selesai & lulus KAK
    score = {k: np.mean([res[f"{k}|{v}"]["cte_rms_cm"][0] for v in SPEEDS]) for k in KS}
    ok = [k for k in KS if all(res[f"{k}|{v}"]["selesai"][0] == 1.0 and res[f"{k}|{v}"]["kak_lulus"][0] == 1.0 for v in SPEEDS)]
    best_k = min(ok or KS, key=lambda k: score[k])
    json.dump(dict(stanley=res, rl=rl_s, best_k=best_k, score=score, rows=rows), open(os.path.join(out, "stanley_sweep.json"), "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6), sharey=True)
    for a_, v in zip(ax, SPEEDS):
        m = [res[f"{k}|{v}"]["cte_rms_cm"][0] for k in KS]
        s = [res[f"{k}|{v}"]["cte_rms_cm"][1] for k in KS]
        a_.errorbar(KS, m, yerr=s, fmt="o-", color="#1f6fd1", capsize=3, label="Stanley (std antar 5 seed noise)")
        for p, c in (("car_v2", "#e08a1f"), ("car_v2abs", "#d6372b")):
            mu, sd, n = rl_s[f"{p}|{v}"]["cte_rms_cm"]
            a_.axhspan(mu - sd, mu + sd, color=c, alpha=0.15)
            a_.axhline(mu, color=c, lw=1.5, label=f"PPO-L {p} (mean ± std {n} seed)")
        a_.axhline(5.0, color="k", ls="--", lw=1, label="batas KAK 5 cm")
        a_.axvline(1.0, color="0.5", ls=":", lw=1)
        a_.set_title(f"v_real = {v} m/s (dengan noise)")
        a_.set_xlabel("gain Stanley k"); a_.grid(alpha=0.3)
    ax[0].set_ylabel("RMS CTE terukur [cm]")
    ax[0].legend(fontsize=8)
    fig.suptitle(f"Lintasan nyata (sim): Stanley k-sweep vs PPO-L. Stanley terbaik k = {best_k}")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "stanley_sweep.png"), dpi=130)
    print("Stanley RMS CTE [cm] (mean 5 seed noise):")
    print("   k   " + "".join(f"  v={v:<6}" for v in SPEEDS) + "  rata2   selesai  lulusKAK")
    for k in KS:
        r = [res[f"{k}|{v}"] for v in SPEEDS]
        print(f"{k:5.2f} " + "".join(f"  {x['cte_rms_cm'][0]:5.2f}±{x['cte_rms_cm'][1]:.2f}" for x in r)
              + f"  {score[k]:5.2f}   {np.mean([x['selesai'][0] for x in r]):.2f}     {np.mean([x['kak_lulus'][0] for x in r]):.2f}")
    for p in ("car_v2", "car_v2abs"):
        print(f"PPO-L {p:9s}" + "".join(f"  {rl_s[f'{p}|{v}']['cte_rms_cm'][0]:5.2f}±{rl_s[f'{p}|{v}']['cte_rms_cm'][1]:.2f}" for v in SPEEDS))
    print("Stanley terbaik k =", best_k)
    return best_k


# ----------------------------------------------------------------------------- 2. cost di path acak training
def _cost_job(args):
    spec, seed = args
    from car_env import CarEnv
    from config import PRESETS
    from evaluate_car import make_controller
    import math
    cfg = PRESETS["car_train"](e_max=0.04)
    env = CarEnv(cfg)
    ctl = make_controller(spec)
    obs, info = env.reset(seed=50_000 + seed)
    Jc = Je = 0.0
    done = False
    n = 0
    while not done:
        if hasattr(ctl, "act"):
            cmd = float(np.clip(ctl.act(obs)[0], -1, 1)) * env.delta_max_nom
        else:
            cmd = float(ctl(env))
        obs, r, te, tr, info = env.step_delta(cmd)
        Jc += info["cost"]
        Je += info["cost_e"]
        n += 1
        done = te or tr
    return dict(spec=list(spec), seed=seed, Jc=Jc, Je=Je, reached=bool(info["reached"]), failed=bool(info["failed"]),
                steps=n, v=env.v_ss)


def costs(out, best_k, rl_prefix="car_v2abs", n_ep=200, procs=None, margin=0.15):
    from multiprocessing import Pool
    specs = [("stanley", float(best_k)), ("stanley", 1.0)] + \
            [("rl", f"runs/{rl_prefix}_s{s}/best.pt") for s in (1, 2, 3)]
    jobs = [(sp, i) for sp in specs for i in range(n_ep)]
    t0 = time.time()
    with Pool(procs or os.cpu_count()) as pool:
        rows = pool.map(_cost_job, jobs, chunksize=4)
    print(f"cost: {len(jobs)} episode, {time.time() - t0:.0f} s")
    summ = {}
    for sp in specs:
        rs = [r for r in rows if r["spec"] == list(sp)]
        summ[f"{sp[0]}:{sp[1]}"] = dict(Jc=float(np.mean([r["Jc"] for r in rs])), Je=float(np.mean([r["Je"] for r in rs])),
                                        Jc_std=float(np.std([r["Jc"] for r in rs])), Je_std=float(np.std([r["Je"] for r in rs])),
                                        reached=float(np.mean([r["reached"] for r in rs])),
                                        steps=float(np.mean([r["steps"] for r in rs])))
    rl_keys = [k for k in summ if k.startswith("rl:")]
    rl_mean = {m: float(np.mean([summ[k][m] for k in rl_keys])) for m in ("Jc", "Je", "reached", "steps")}
    st = summ[f"stanley:{float(best_k)}"]
    # batas feasible: pasangan (J_C, J_E) yang DICAPAI BERSAMA oleh satu kontroler deterministik, yaitu kontroler
    # dengan tingkat selesai tertinggi di antara Stanley terbaik (sweep lintasan nyata) dan PPO-L seed terbaik, + margin.
    # (J_C dan J_E per episode dipengaruhi kegagalan: episode gagal lebih pendek -> J_E kecil, tetapi J_C + c_term 20,
    #  sehingga "J_E kecil" saja tidak berarti kontroler lebih baik.)
    best_rl = max(rl_keys, key=lambda k: summ[k]["reached"])
    cand = {f"PPO-L terbaik ({best_rl[3:]})": summ[best_rl], f"Stanley k={best_k}": st}
    ref_name = max(cand, key=lambda n: cand[n]["reached"])
    ref = cand[ref_name]
    d_c = round(ref["Jc"] * (1 + margin), 1)
    d_e = round(ref["Je"] * (1 + margin), 1)
    res = dict(summary=summ, rl_mean=rl_mean, ref=ref_name, margin=margin, cost_limit=d_c, cost_limit_e=d_e,
               n_ep=n_ep, old_limits=dict(cost_limit=15, cost_limit_e=50), rows=rows)
    json.dump(res, open(os.path.join(out, "costs_training_dist.json"), "w"), indent=1)
    for k, s in summ.items():
        print(f"{k:32s} J_C {s['Jc']:6.1f} ± {s['Jc_std']:5.1f}   J_E {s['Je']:6.1f} ± {s['Je_std']:5.1f}   "
              f"selesai {s['reached']:.2f}   langkah {s['steps']:.0f}")
    print(f"PPO-L rata-rata 3 seed: J_C {rl_mean['Jc']:.1f}  J_E {rl_mean['Je']:.1f}  selesai {rl_mean['reached']:.2f}")
    print(f"acuan: {ref_name} -> batas baru d = {d_c}, d_e = {d_e} (margin {int(margin*100)} %)")
    return d_c, d_e


# ----------------------------------------------------------------------------- 3. analisis training
def training_report(out, prefix, d_c, d_e):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rep = {}
    fig, ax = plt.subplots(1, 4, figsize=(18, 3.8))
    for s in (1, 2, 3):
        h = json.load(open(f"runs/{prefix}_s{s}/history.json"))
        n = len(h)
        tail = h[int(0.75 * n):]
        jc = np.array([r["ep_cost"] for r in tail if r["ep_cost"] is not None])
        je = np.array([r["ep_cost_e"] for r in tail if r["ep_cost_e"] is not None])
        lam = np.array([r["lam"] for r in h]); lam_e = np.array([r["lam_e"] for r in h])
        q = n // 4

        def slope(x):   # perubahan per 100 iterasi di kuartal terakhir
            return float(np.polyfit(np.arange(q), x[-q:], 1)[0] * 100)
        rep[f"s{s}"] = dict(Jc_last25=float(jc.mean()), Je_last25=float(je.mean()),
                            feasible_frac_last25=float(np.mean([(r["ep_cost"] or 1e9) <= d_c and (r["ep_cost_e"] or 1e9) <= d_e
                                                                for r in tail])),
                            reach_last25=float(np.mean([r["reach_rate"] or 0 for r in tail])),
                            lam_end=float(lam[-1]), lam_e_end=float(lam_e[-1]),
                            lam_slope_per100=slope(lam), lam_e_slope_per100=slope(lam_e),
                            lam_q3_mean=float(lam[2 * q:3 * q].mean()), lam_q4_mean=float(lam[3 * q:].mean()),
                            lam_e_q3_mean=float(lam_e[2 * q:3 * q].mean()), lam_e_q4_mean=float(lam_e[3 * q:].mean()))
        st = [r["steps"] for r in h]
        sm = lambda x: np.convolve(np.nan_to_num(np.array(x, float)), np.ones(9) / 9, mode="same")  # noqa: E731
        ax[0].plot(st, sm([r["reach_rate"] or 0 for r in h]), lw=1, label=f"s{s}")
        ax[1].plot(st, sm([r["ep_cost"] or np.nan for r in h]), lw=1)
        ax[2].plot(st, sm([r["ep_cost_e"] or np.nan for r in h]), lw=1)
        ax[3].plot(st, lam, lw=1, color=f"C{s-1}"); ax[3].plot(st, lam_e, lw=1, ls=":", color=f"C{s-1}")
    ax[1].axhline(d_c, color="k", ls="--", lw=1, label=f"d = {d_c}")
    ax[2].axhline(d_e, color="k", ls="--", lw=1, label=f"d_e = {d_e}")
    for a_, t in zip(ax, ["proporsi selesai", "J_C per episode", "J_E per episode", "λ (garis), λ_e (titik)"]):
        a_.set_title(t); a_.grid(alpha=0.3); a_.set_xlabel("langkah"); a_.legend(fontsize=8)
    fig.suptitle(f"Training {prefix} (batas feasible)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"training_{prefix}.png"), dpi=120)
    mean = {k: float(np.mean([rep[s][k] for s in rep])) for k in rep["s1"]}
    rep["mean"] = mean
    json.dump(rep, open(os.path.join(out, f"training_{prefix}.json"), "w"), indent=1)
    for s, r in rep.items():
        print(f"{s:5s} J_C(25% akhir) {r['Jc_last25']:5.1f} (d {d_c})  J_E {r['Je_last25']:6.1f} (d_e {d_e})  "
              f"iter feasible {r['feasible_frac_last25']*100:4.0f}%  selesai {r['reach_last25']:.2f} | "
              f"λ akhir {r['lam_end']:6.2f} (Q3 {r['lam_q3_mean']:.2f} -> Q4 {r['lam_q4_mean']:.2f}, slope {r['lam_slope_per100']:+.2f}/100it)  "
              f"λ_e akhir {r['lam_e_end']:6.2f} (Q3 {r['lam_e_q3_mean']:.2f} -> Q4 {r['lam_e_q4_mean']:.2f}, slope {r['lam_e_slope_per100']:+.2f}/100it)")
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["sweep", "sweep_extra", "costs", "training", "evalrl"])
    ap.add_argument("--ks", default="4,5,6", help="k untuk sweep_extra")
    ap.add_argument("--runs", default="car_v2abs_feas")
    ap.add_argument("--procs", type=int, default=None)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.what == "sweep":
        sweep(a.out, a.procs)
    elif a.what == "sweep_extra":
        sweep_extra(a.out, [float(x) for x in a.ks.split(",")], a.procs)
    elif a.what == "costs":
        best_k = json.load(open(os.path.join(a.out, "stanley_sweep.json")))["best_k"]
        costs(a.out, best_k, procs=a.procs)
    elif a.what == "training":
        c = json.load(open(os.path.join(a.out, "costs_training_dist.json")))
        training_report(a.out, a.runs, c["cost_limit"], c["cost_limit_e"])
    elif a.what == "evalrl":
        from multiprocessing import Pool
        from evaluate_car import aggregate, write_tables
        best_k = json.load(open(os.path.join(a.out, "stanley_sweep.json")))["best_k"]
        specs = [("Stanley k=1.0 (mobil)", ("stanley", 1.0)), (f"Stanley k={best_k} (terbaik sweep)", ("stanley", float(best_k)))]
        for pre in a.runs.split(","):
            for ck in ("best.pt", "last.pt"):
                for s in (1, 2, 3):
                    specs.append((f"PPO-L {pre} [{ck}]", ("rl", f"runs/{pre}_s{s}/{ck}")))
        jobs = [(n, sp, v, nz, sd) for n, sp in specs for v in SPEEDS
                for nz, sd in [(False, 0)] + [(True, x) for x in NOISE_SEEDS]]
        with Pool(a.procs or os.cpu_count()) as pool:
            rows = pool.map(_real_job, jobs, chunksize=2)
        agg = aggregate(rows)
        json.dump(dict(rows=rows, agg=agg), open(os.path.join(a.out, "kak_eval_feas.json"), "w"), indent=1)
        write_tables(agg, a.out, "Metrik KAK di lintasan nyata (sim) - batas feasible, rata-rata 3 seed")
        os.replace(os.path.join(a.out, "kak_table.md"), os.path.join(a.out, "kak_table_feas.md"))
        os.replace(os.path.join(a.out, "kak_table.csv"), os.path.join(a.out, "kak_table_feas.csv"))
        for g in agg:
            if g["noise"]:
                print(f"{g['name']:34s} v={g['v']:.2f}  CTE {g['cte_rms_cm']:.2f}±{g['cte_rms_cm_std']:.2f}  "
                      f"dmax {g['steer_maks_deg']:.1f}  osc {g['osc_amp_deg_>1Hz']:.2f}  lock {g['lock_%']:.1f}  "
                      f"selesai {g['selesai']:.2f}  KAK {g['kak_lulus']:.2f}")


if __name__ == "__main__":
    main()

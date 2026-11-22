"""Evaluasi kontroler di lintasan NYATA (preset car): Stanley k=1 (setelan mobil), Stanley tuned, PPO-L.

  python evaluate_car.py tune                      # tuning k Stanley di path acak training -> results/car/stanley_tuning.json
  python evaluate_car.py eval --runs car_v2 car_v2abs   # tabel KAK -> results/car/kak_table.{md,csv,json} + plot

Metrik KAK dihitung dengan fungsi yang SAMA seperti di mobil: pi_code/analyze_run.metrics + kak_check
(cte_rms dari CTE terukur pada frame lock, steer_maks, osc_amp_deg_>1Hz, lock %), ditambah selesai/gagal.
Skenario: noise {tanpa, dengan} x v_real {0.11, 0.20, 0.30} m/s. "Tanpa noise" = noise detektor 0 dan kecepatan
tanpa fluktuasi. "Dengan noise" = noise hasil fit + fluktuasi kecepatan, NOISE_SEEDS seed per kontroler.
Untuk PPO-L: mean +- std antar 3 seed TRAINING (tiap seed training dirata-rata atas seed noise).
Untuk Stanley: deterministik tanpa noise; dengan noise mean +- std antar seed noise.
"""
import argparse
import csv
import importlib.util
import json
import math
import os
import time

import numpy as np

OUT = "results/car"
SPEEDS = (0.11, 0.20, 0.30)
NOISE_SEEDS = (0, 1, 2, 3, 4)
NO_NOISE = dict(noise_pos=0.0, noise_dir_deg=0.0, spike_prob=0.0, v_fluct_std=0.0)
_AR = None


def analyze_run():
    global _AR
    if _AR is None:
        from car_model import data_dir
        spec = importlib.util.spec_from_file_location("pi_analyze_run", os.path.join(data_dir(), "pi_code", "analyze_run.py"))
        _AR = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_AR)
    return _AR


def to_pi_log(lg):
    """Log simulasi -> dict kolom log.csv Pi (semua langkah dianggap armed)."""
    n = len(lg["t"])
    dt = np.diff(lg["t"], prepend=0.0)
    return dict(t=lg["t"], dt=dt, armed=np.ones(n), has_lock=lg["has_lock"], cte_m=lg["cte_meas"], he_rad=lg["he_meas"],
                delta_cmd_rad=np.nan_to_num(lg["delta_cmd"]), delta_sent_rad=lg["delta_sent"], v_cmd_mps=lg["v"])


def kak(lg):
    ar = analyze_run()
    m = ar.metrics(to_pi_log(lg))
    m = {k: float(v) for k, v in m.items()}
    checks = ar.kak_check(m)
    m["kak_lulus"] = bool(all(ok for _, ok in checks))
    m["selesai"] = bool(lg["reached"])
    m["gagal"] = bool(lg["failed"])
    m["true_ct_rms_cm"] = float(100 * np.sqrt(np.mean(lg["ct"] ** 2)))
    m["max_alpha_deg"] = float(np.degrees(np.max(np.abs(lg["alpha"]))))
    return m


# ----------------------------------------------------------------------------- kontroler
class StanleyK:
    def __init__(self, k):
        from car_env import PiStanley
        self.k = k
        self.ctl = PiStanley(k=k)

    def __call__(self, env):
        return self.ctl(env)


def make_controller(spec):
    """spec: ('stanley', k) atau ('rl', path_ckpt)."""
    if spec[0] == "stanley":
        return StanleyK(spec[1])
    from controllers import RLPolicy
    return RLPolicy(spec[1])


def run_real(spec, v, noise, seed):
    from car_env import run_car_episode
    from config import PRESETS
    from validate_car import real_track_env
    ctl = make_controller(spec)
    preset = "car_train" if spec[0] == "rl" else "car"
    cfg = PRESETS[preset](**({} if noise else NO_NOISE))
    env = real_track_env(cfg, v_override=v)
    lg = run_car_episode(env, ctl, seed=seed)
    return lg


def _eval_job(args):
    name, spec, v, noise, seed = args
    lg = run_real(spec, v, noise, seed)
    m = kak(lg)
    return dict(name=name, spec=list(spec), v=v, noise=noise, seed=seed, **m)


# ----------------------------------------------------------------------------- tuning Stanley
def _tune_job(args):
    k, seed = args
    from car_env import CarEnv, run_car_episode
    from config import PRESETS
    env = CarEnv(PRESETS["car_train"]())
    lg = run_car_episode(env, StanleyK(k), seed=10_000 + seed)
    lock = lg["has_lock"] > 0
    return dict(k=k, seed=seed, reached=bool(lg["reached"]),
                cte_rms=float(100 * np.sqrt(np.mean(lg["cte_meas"][lock] ** 2))) if lock.any() else np.nan,
                true_ct_rms=float(100 * np.sqrt(np.mean(lg["ct"] ** 2))))


def tune(ks=(0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0), n_ep=150, procs=None, tol=0.03):
    """Pilih k di path acak training (DR penuh, seed berbeda dari training): di antara k dengan tingkat selesai
    >= (terbaik - tol), ambil RMS CTE terukur terkecil."""
    from multiprocessing import Pool
    with Pool(procs or os.cpu_count()) as pool:
        res = pool.map(_tune_job, [(k, s) for k in ks for s in range(n_ep)], chunksize=4)
    table = []
    for k in ks:
        r = [x for x in res if x["k"] == k]
        table.append(dict(k=k, reached=float(np.mean([x["reached"] for x in r])),
                          cte_rms=float(np.nanmean([x["cte_rms"] for x in r])),
                          true_ct_rms=float(np.mean([x["true_ct_rms"] for x in r]))))
    top = max(t["reached"] for t in table)
    best = min([t for t in table if t["reached"] >= top - tol], key=lambda t: t["cte_rms"])
    return dict(table=table, best_k=best["k"], n_ep=n_ep, rule=f"selesai >= terbaik - {tol}, lalu RMS CTE terkecil")


# ----------------------------------------------------------------------------- tabel
METRICS = [("cte_rms_cm", "RMS CTE [cm]"), ("steer_maks_deg", "δ maks [°]"), ("osc_amp_deg_>1Hz", "osc >1 Hz [°]"),
           ("lock_%", "lock [%]"), ("selesai", "selesai"), ("kak_lulus", "lulus KAK"), ("true_ct_rms_cm", "RMS ct sebenarnya [cm]"),
           ("max_alpha_deg", "max |α| [°]")]


def aggregate(rows):
    """rows dari _eval_job -> per (kontroler, noise, v): mean +- std. PPO-L: antar seed training."""
    out = []
    keys = sorted({(r["name"], r["noise"], r["v"]) for r in rows}, key=lambda x: (x[0], x[1], x[2]))
    for name, noise, v in keys:
        rs = [r for r in rows if (r["name"], r["noise"], r["v"]) == (name, noise, v)]
        groups = {}
        for r in rs:                                      # kelompok = seed training (RL) atau satu grup (Stanley)
            g = r["spec"][1] if r["spec"][0] == "rl" else "stanley"
            groups.setdefault(g, []).append(r)
        per_group = [{k: float(np.mean([float(x[k]) for x in grp])) for k, _ in METRICS} for grp in groups.values()]
        src = per_group if len(per_group) > 1 else [{k: float(x[k]) for k, _ in METRICS} for x in rs]
        agg = dict(name=name, noise=noise, v=v, n=len(src))
        for k, _ in METRICS:
            vals = np.array([s[k] for s in src], dtype=float)
            agg[k] = float(np.nanmean(vals))
            agg[k + "_std"] = float(np.nanstd(vals))
        out.append(agg)
    return out


def write_tables(agg, out, title):
    md = [f"# {title}", "",
          "mean ± std. PPO-L: antar 3 seed training (tiap seed dirata-rata atas seed noise). Stanley: antar seed noise "
          "(tanpa noise = deterministik). Fraksi `selesai`/`lulus KAK` = proporsi run.", ""]
    for noise in (False, True):
        md += [f"## {'Dengan' if noise else 'Tanpa'} noise", "",
               "| Kontroler | v [m/s] | " + " | ".join(lab for _, lab in METRICS) + " |",
               "|---|---|" + "---|" * len(METRICS)]
        for a in [x for x in agg if x["noise"] == noise]:
            cells = []
            for k, _ in METRICS:
                m, s = a[k], a[k + "_std"]
                cells.append(f"{m:.2f}" if k in ("selesai", "kak_lulus") else f"{m:.2f} ± {s:.2f}")
            md.append(f"| {a['name']} | {a['v']:.2f} | " + " | ".join(cells) + " |")
        md.append("")
    open(os.path.join(out, "kak_table.md"), "w", encoding="utf-8").write("\n".join(md))
    with open(os.path.join(out, "kak_table.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(agg[0]))
        w.writeheader()
        w.writerows(agg)


def plot_runs(specs, out, v=0.11):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from validate_car import real_data, real_dist
    fig, ax = plt.subplots(4, 1, figsize=(11, 11), sharex=True)
    real = real_data()
    sr = real_dist(real, 0.976)
    ax[0].plot(sr, real["cte"] * 100, "k", lw=0.8, label="mobil asli Stanley k=1 (log)")
    ax[2].plot(sr, np.degrees(real["delta"]), "k", lw=0.8)
    for i, (name, spec) in enumerate(specs):
        lg = run_real(spec, v, True, 0)
        dist = np.concatenate([[0], np.cumsum(lg["v"][1:] * np.diff(lg["t"]))])
        c = f"C{i}"
        ax[0].plot(dist, lg["cte_meas"] * 100, c, lw=1, label=f"{name} (sim, noise seed 0)")
        ax[1].plot(dist, np.degrees(lg["he_meas"]), c, lw=1)
        ax[2].plot(dist, np.degrees(lg["delta_sent"]), c, lw=1)
        ax[3].plot(dist, np.degrees(lg["alpha"]), c, lw=1)
    ax[0].axhspan(-5, 5, color="green", alpha=0.07)
    for a_, lab in zip(ax, ("CTE terukur [cm]", "HE terukur [deg]", "δ terkirim [deg]", "α sebenarnya [deg]")):
        a_.set_ylabel(lab); a_.grid(alpha=0.3)
    for sgn in (1, -1):
        ax[3].axhline(sgn * 30, color="k", ls="--", lw=0.8)
    ax[0].legend(fontsize=8)
    ax[-1].set_xlabel("jarak tempuh [m]")
    fig.suptitle(f"Lintasan nyata, v_real = {v} m/s, dengan noise")
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"real_track_v{v:.2f}.png"), dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["tune", "eval"])
    ap.add_argument("--runs", nargs="*", default=["car_v2", "car_v2abs"], help="prefix run PPO-L (runs/<prefix>_s1..3)")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--procs", type=int, default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from multiprocessing import Pool
    if a.what == "tune":
        t0 = time.time()
        res = tune(procs=a.procs)
        json.dump(res, open(os.path.join(a.out, "stanley_tuning.json"), "w"), indent=1)
        for t in res["table"]:
            print(f"k={t['k']:5.2f}  selesai {t['reached']*100:5.1f} %  RMS CTE {t['cte_rms']:.2f} cm  ct sebenarnya {t['true_ct_rms']:.2f}")
        print(f"k terbaik = {res['best_k']}  ({time.time() - t0:.0f} s)")
        return
    tuned = json.load(open(os.path.join(a.out, "stanley_tuning.json")))["best_k"]
    specs = [("Stanley k=1.0 (mobil)", ("stanley", 1.0)), (f"Stanley k={tuned} (tuned)", ("stanley", float(tuned)))]
    for r in a.runs:
        for s in a.seeds.split(","):
            p = os.path.join("runs", f"{r}_s{s}", a.ckpt)
            if os.path.exists(p):
                specs.append((f"PPO-L {r}", ("rl", p)))
    jobs = []
    for name, spec in specs:
        for v in SPEEDS:
            jobs.append((name, spec, v, False, 0))
            for sd in NOISE_SEEDS:
                jobs.append((name, spec, v, True, sd))
    t0 = time.time()
    with Pool(a.procs or os.cpu_count()) as pool:
        rows = pool.map(_eval_job, jobs, chunksize=2)
    agg = aggregate(rows)
    json.dump(dict(rows=rows, agg=agg, tuned_k=tuned, ckpt=a.ckpt), open(os.path.join(a.out, "kak_eval.json"), "w"), indent=1)
    write_tables(agg, a.out, "Metrik KAK di lintasan nyata (simulasi preset car)")
    first = {}
    for name, spec in specs:
        first.setdefault(name, spec)
    for v in SPEEDS:
        plot_runs(list(first.items()), a.out, v)
    print(f"-> {os.path.join(a.out, 'kak_table.md')}")
    print(f"({len(jobs)} episode, {time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()

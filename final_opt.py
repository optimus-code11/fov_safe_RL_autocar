"""Optimasi PPO-L agar mengalahkan Stanley k = 1.0 (KAK) di lintasan nyata (sim preset car, 0.11 m/s, dengan noise)
pada RMS CTE DAN RMS HE detektor, lock >= Stanley, lulus KAK 100 %, osc maks <= 2 deg.
Run -> runs/car_opt_*, hasil -> results/car/opt/ (hasil lama tidak ditimpa).

  python final_opt.py identity              # bukti preset lama identik: c3_s1 & Stanley k=1 == results/car/final
  python final_opt.py dist                  # distribusi R_min nyata path car_opt (train & validasi)
  python final_opt.py costs                 # d_L, d_he dari Stanley k = 1.0 di distribusi training car_opt
  bash results/car/opt/train.sh             # varian a/b/c x 3 seed
  python final_opt.py val_ref               # Stanley k = 1.0 di set validasi (pasangan)
  python final_opt.py select --runs car_opt_a   # pilih checkpoint per seed (validasi berpasangan vs Stanley k=1)
  python final_opt.py evalreal --runs car_opt_a # lintasan nyata, 10 seed noise
  python final_opt.py testset --runs car_opt_a  # set uji 40 path (final_he.test_paths)
  python final_opt.py report

Lintasan nyata dan set uji 40 path TIDAK dipakai untuk training maupun pemilihan.
"""
import argparse
import glob
import json
import os
import shutil
import time

import numpy as np

import final as F

OUT = "results/car/opt"
SRC = "results/car/final"
PRESET = "car_opt"
VAL_SEED0 = 98_000          # set validasi (training memakai seed dari rng run; validasi lama: 95000+ / 96000+)
N_VAL = 60
OSC_GATE = 2.0              # osc maks per episode validasi [deg]


# ----------------------------------------------------------------------------- 0. identitas preset lama
def identity(procs=None):
    """Evaluasi ulang runs/car_final_c3_s1/val_best.pt dan Stanley k = 1.0 di lintasan nyata (10 seed noise) dengan kode
    sekarang, lalu bandingkan PER BARIS dengan results/car/final (rl_real_car_final_c3.json, stanley_real.json)."""
    ck = "runs/car_final_c3_s1/val_best.pt"
    jobs = [(("rl", ck), s) for s in F.NOISE_SEEDS] + [(("stanley", 1.0), s) for s in F.NOISE_SEEDS]
    with F._pool(procs) as p:
        rows = p.map(F._real_job, jobs, chunksize=1)
    old_rl = [r for r in json.load(open(f"{SRC}/rl_real_car_final_c3.json"))["rows"] if r["spec"][1] == ck]
    old_st = [r for r in json.load(open(f"{SRC}/stanley_real.json"))["rows"] if r["spec"] == ["stanley", 1.0]]
    rep, ok = {}, True
    for name, old, new in (("c3_s1", old_rl, rows[:len(F.NOISE_SEEDS)]), ("stanley_k1", old_st, rows[len(F.NOISE_SEEDS):])):
        old = sorted(old, key=lambda r: r["seed"])
        n_diff, maxd = 0, 0.0
        for a, b in zip(old, new):
            assert a["seed"] == b["seed"]
            for k, v in a.items():
                if k in ("spec",):
                    continue
                w = b.get(k)
                if isinstance(v, float) and isinstance(w, float) and np.isnan(v) and np.isnan(w):
                    continue
                if v != w:
                    n_diff += 1
                    if isinstance(v, (int, float)) and isinstance(w, (int, float)):
                        maxd = max(maxd, abs(float(v) - float(w)))
        agg_old, agg_new = F.agg(old), F.agg(new)
        rep[name] = dict(n_rows=len(new), n_field_diff=n_diff, max_abs_diff=maxd,
                         old=dict(cte=agg_old["cte_rms_cm"], he=agg_old["he_rms_deg"]),
                         new=dict(cte=agg_new["cte_rms_cm"], he=agg_new["he_rms_deg"]))
        ok &= n_diff == 0
        print(f"{name}: {len(new)} episode, beda field {n_diff}, |beda| maks {maxd:.3g}; RMS CTE {agg_old['cte_rms_cm']:.4f} -> "
              f"{agg_new['cte_rms_cm']:.4f}, RMS HE {agg_old['he_rms_deg']:.4f} -> {agg_new['he_rms_deg']:.4f}")
    rep["identical"] = bool(ok)
    json.dump(rep, open(f"{OUT}/identity.json", "w"), indent=1)
    print("IDENTIK" if ok else "TIDAK IDENTIK")
    return ok


# ----------------------------------------------------------------------------- 3. distribusi path
TRAIN_DIST_SEED = 4242       # hanya untuk MELAPORKAN distribusi training (training sendiri memakai rng per run)


def _path_stats(seeds):
    from car_env import CarEnv
    from car_model import path_min_radius
    from config import PRESETS
    env = CarEnv(PRESETS[PRESET]())
    out = []
    for s in seeds:
        env.reset(seed=int(s))
        out.append(dict(kind=env.path_kind, r_min=path_min_radius(env.path), length=float(env.path.s[-1])))
    return out


def dist(n_train=600):
    rng = np.random.default_rng(TRAIN_DIST_SEED)
    sets = {"train": _path_stats(rng.integers(1 << 30, size=n_train)),
            "val": _path_stats(VAL_SEED0 + np.arange(N_VAL))}
    edges = (0.0, 0.5, 0.6, 0.7, 0.8, 1.0, 1.2, 1.5, np.inf)
    L = ["# Distribusi path preset `car_opt` (training & validasi)", "",
         "Campuran 50 % S-curve (lead-in 0.3 m, lurus 0.2–0.5 m → busur R 0.8–1.2 m → busur berlawanan R 0.5–0.8 m → "
         "lurus 0.5–0.9 m, arah acak, panjang 2.5–3.5 m, belok per busur ≤ 150°) + 50 % path acak car_final "
         "(R_min ditarik U(0.5, 1.5) m, panjang 2.5–4 m). R_min NYATA = 1/max|κ| setelah perataan 0.15 m. "
         f"Training: {n_train} path contoh (seed laporan {TRAIN_DIST_SEED}); validasi: {N_VAL} path (seed {VAL_SEED0}+).", ""]
    for name, rows in sets.items():
        L += [f"## {name}", "", "| jenis | n | R_min min / median / maks [m] | panjang (termasuk lead-in) [m] |", "|---|---|---|---|"]
        for kind in ("scurve", "random", None):
            rr = [x for x in rows if kind is None or x["kind"] == kind]
            r = np.array([x["r_min"] for x in rr])
            ln = np.array([x["length"] for x in rr])
            L.append(f"| {kind or 'semua'} | {len(rr)} | {r.min():.2f} / {np.median(r):.2f} / {r.max():.2f} | "
                     f"{ln.min():.2f}–{ln.max():.2f} |")
        r = np.array([x["r_min"] for x in rows])
        hist = np.histogram(r, bins=edges)[0]
        L += ["", "| R_min [m] | " + " | ".join(f"{a:g}–{b:g}" for a, b in zip(edges[:-1], edges[1:])) + " |",
              "|---|" + "---|" * len(hist), "| % path | " + " | ".join(f"{100 * h / len(r):.0f}" for h in hist) + " |", ""]
    json.dump(sets, open(f"{OUT}/distribution.json", "w"), indent=1)
    open(f"{OUT}/distribution.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


# ----------------------------------------------------------------------------- 2. batas cost dari Stanley k = 1.0
def _cost_job(args):
    k, seed = args
    from car_env import CarEnv, PiStanley
    from config import PRESETS
    env = CarEnv(PRESETS[PRESET](he_cost_mode="quad", he_cost_ref_deg=10.0))
    ctl = PiStanley(k=k)
    env.reset(seed=70_000 + seed)
    Jc = Jh = Jh_ind = 0.0
    n, done = 0, False
    while not done:
        _, _, te, tr, info = env.step_delta(float(ctl(env)))
        Jc += info["cost"]
        Jh += info["cost_he"]
        Jh_ind += float(abs(info["he_det0"]) >= np.deg2rad(15.0))
        n += 1
        done = te or tr
    return dict(k=k, seed=seed, Jc=Jc, Jh=Jh / n, Jh_ind=Jh_ind / n, reached=bool(info["reached"]), steps=n)


def costs(procs=None, n_ep=300, factor=0.95):
    """J_C (frame tanpa lock + c_term bila gagal, jumlah per episode) dan J_he (rata-rata (he_det0/10 deg)^2 per langkah)
    Stanley k = 0.8/1.0/1.2 di distribusi training car_opt (DR penuh, seed 70000+). d = factor x Stanley k = 1.0."""
    ks = F.KAK_KS
    t0 = time.time()
    with F._pool(procs) as p:
        rows = p.map(_cost_job, [(k, i) for k in ks for i in range(n_ep)], chunksize=4)
    summ = {str(k): {m: float(np.mean([r[m] for r in rows if r["k"] == k])) for m in ("Jc", "Jh", "Jh_ind", "reached", "steps")}
            for k in ks}
    k1 = summ["1.0"]
    res = dict(summary=summ, factor=factor, d_L=round(k1["Jc"] * factor, 2), d_he=round(k1["Jh"] * factor, 3),
               d_he_c=round(k1["Jh"] * factor * 0.9, 3), he_cost_ref_deg=10.0, n_ep=n_ep, preset=PRESET, rows=rows)
    json.dump(res, open(f"{OUT}/costs_{PRESET}.json", "w"), indent=1)
    print(f"cost: {len(rows)} episode, {time.time() - t0:.0f} s")
    for k, s in summ.items():
        print(f"  Stanley k={k}: J_C {s['Jc']:.2f}  J_he {s['Jh']:.3f} (HE rms ~{10*np.sqrt(s['Jh']):.1f} deg)  "
              f"frac|he|>=15 {s['Jh_ind']:.3f}  selesai {s['reached']:.2f}  langkah {s['steps']:.0f}")
    print(f"d_L = {res['d_L']}, d_he = {res['d_he']} (varian c: {res['d_he_c']}), faktor {factor}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["identity", "dist", "costs"])
    ap.add_argument("--runs", default="car_opt_a")
    ap.add_argument("--procs", type=int, default=None)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.what == "identity":
        identity(a.procs)
    elif a.what == "dist":
        dist()
    elif a.what == "costs":
        costs(a.procs)


if __name__ == "__main__":
    main()

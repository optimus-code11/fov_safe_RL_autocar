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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["identity"])
    ap.add_argument("--runs", default="car_opt_a")
    ap.add_argument("--procs", type=int, default=None)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.what == "identity":
        identity(a.procs)


if __name__ == "__main__":
    main()

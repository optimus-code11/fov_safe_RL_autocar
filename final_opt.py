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


# ----------------------------------------------------------------------------- 4. validasi berpasangan & pemilihan
VARIANTS = ("car_opt_a", "car_opt_b", "car_opt_c")
VARIANT_DESC = {"car_opt_a": "det_clean, w_psi 1 / w_alpha 1 / w_e 2, tanpa cost HE",
                "car_opt_b": "det_clean, w_psi 0 / w_alpha 0 / w_e 2, cost HE d_he = 1.976",
                "car_opt_c": "det_clean, w_psi 0 / w_alpha 0 / w_e 2, cost HE d_he = 1.778 (0.9x)"}


def _val_job(args):
    ck, i = args
    from car_env import CarEnv, PiStanley, run_car_episode
    from config import PRESETS
    from controllers import RLPolicy
    from evaluate_car import kak
    env = CarEnv(PRESETS[PRESET]())           # DR penuh car_opt; path + parameter + noise ditentukan seed (sama untuk semua)
    ctl = PiStanley(k=float(ck.split(":")[1])) if ck.startswith("stanley:") else RLPolicy(ck)
    m = kak(run_car_episode(env, ctl, seed=VAL_SEED0 + i))
    return dict(ck=ck, i=i, passed=bool(m["kak_lulus"] and m["selesai"]), osc=m["osc_amp_deg_>1Hz"],
                cte=m["cte_rms_cm"], he=m["he_rms_deg"], lock=m["lock_%"], kind=env.path_kind)


def val_ref(procs=None):
    with F._pool(procs) as p:
        rows = p.map(_val_job, [("stanley:1.0", i) for i in range(N_VAL)], chunksize=1)
    json.dump(dict(rows=rows, score=_val_score(rows)), open(f"{OUT}/val_ref_stanley_k1.json", "w"), indent=1)
    s = _val_score(rows)
    print(f"Stanley k=1 (validasi, {N_VAL} path): lulus {s['pass_rate']*100:.0f} %  osc maks {s['osc_max']:.2f}  "
          f"CTE {s['cte']:.2f}  HE {s['he']:.2f}  lock {s['lock']:.2f}")


def _ref_rows():
    return {r["i"]: r for r in json.load(open(f"{OUT}/val_ref_stanley_k1.json"))["rows"]}


def _val_score(rows, ref=None):
    s = dict(pass_rate=float(np.mean([r["passed"] for r in rows])), osc_max=float(np.nanmax([r["osc"] for r in rows])),
             cte=float(np.nanmean([r["cte"] for r in rows])), he=float(np.nanmean([r["he"] for r in rows])),
             lock=float(np.nanmean([r["lock"] for r in rows])))
    if ref is not None:
        st = _val_score(list(ref.values()))
        s["both"] = float(np.mean([r["cte"] < ref[r["i"]]["cte"] and r["he"] < ref[r["i"]]["he"] for r in rows]))
        s["gate"] = bool(s["pass_rate"] >= st["pass_rate"] and s["osc_max"] <= OSC_GATE)
    return s


def sel_key(s):
    """syarat (lulus KAK >= Stanley & osc maks <= 2 deg) -> % path CTE<Stanley DAN HE<Stanley -> RMS CTE terkecil."""
    return (s["gate"], round(s["both"], 6), -s["cte"])


def select(prefix, procs=None):
    ref = _ref_rows()
    rep = dict(stanley_k1=_val_score(list(ref.values())), rule="gate(lulus>=Stanley & osc_max<=2) -> %both -> -CTE")
    for s in (1, 2, 3):
        d = f"runs/{prefix}_s{s}"
        cks = [c.replace("\\", "/") for c in sorted(glob.glob(f"{d}/ckpt_*.pt"))] + [f"{d}/best.pt", f"{d}/last.pt"]
        t0 = time.time()
        with F._pool(procs) as p:
            rows = p.map(_val_job, [(ck, i) for ck in cks for i in range(N_VAL)], chunksize=2)
        sc = {ck: _val_score([x for x in rows if x["ck"] == ck], ref) for ck in cks}
        best = max(cks, key=lambda c: sel_key(sc[c]))
        shutil.copyfile(best, f"{d}/val_best.pt")
        rep[f"s{s}"] = dict(scores=sc, chosen=best, rows=rows)
        b = sc[best]
        print(f"{d}: {len(cks)} kandidat, {time.time() - t0:.0f} s -> {os.path.basename(best)} (syarat {b['gate']}, "
              f"both {b['both']*100:.0f} %, lulus {b['pass_rate']*100:.0f} %, osc maks {b['osc_max']:.2f}, CTE {b['cte']:.2f}, "
              f"HE {b['he']:.2f}, lock {b['lock']:.2f})", flush=True)
    json.dump(rep, open(f"{OUT}/val_select_{prefix}.json", "w"), indent=1)


def chosen_variant():
    """Varian terbaik menurut VALIDASI: jumlah seed yang lulus syarat, lalu rata-rata %both, lalu RMS CTE validasi."""
    best, key = None, None
    for v in VARIANTS:
        p = f"{OUT}/val_select_{v}.json"
        if not os.path.exists(p):
            continue
        d = json.load(open(p))
        sc = [d[f"s{s}"]["scores"][d[f"s{s}"]["chosen"]] for s in (1, 2, 3)]
        k = (sum(x["gate"] for x in sc), float(np.mean([x["both"] for x in sc])), -float(np.mean([x["cte"] for x in sc])))
        if key is None or k > key:
            best, key = v, k
    return best


def training():
    """Kurva training (J_C, J_he, lambda, tingkat selesai) per varian + ringkasan 25 % iterasi terakhir."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lim = json.load(open(f"{OUT}/costs_{PRESET}.json"))
    fig, ax = plt.subplots(4, 3, figsize=(14, 11), sharex=True)
    summ = {}
    for j, v in enumerate(VARIANTS):
        for s in (1, 2, 3):
            h = json.load(open(f"runs/{v}_s{s}/history.json"))
            st = np.array([r["steps"] for r in h]) / 1e6
            g = lambda k: np.array([np.nan if r.get(k) is None else r[k] for r in h], dtype=float)
            ax[0, j].plot(st, g("ep_cost"), lw=0.7, label=f"s{s}")
            ax[1, j].plot(st, g("ep_cost_he"), lw=0.7)
            ax[2, j].plot(st, g("lam"), lw=0.7)
            ax[2, j].plot(st, g("lam_he"), lw=0.7, ls="--")
            ax[3, j].plot(st, g("reach_rate"), lw=0.7)
            tail = h[-len(h) // 4:]
            tg = lambda k: float(np.nanmean([np.nan if r.get(k) is None else r[k] for r in tail]))
            summ[f"{v}_s{s}"] = dict(Jc=tg("ep_cost"), Jh=tg("ep_cost_he") if "ep_cost_he" in h[-1] else None,
                                     lam=h[-1]["lam"], lam_he=h[-1].get("lam_he"), reach=tg("reach_rate"))
        ax[0, j].axhline(lim["d_L"], c="k", ls="--", lw=0.8)
        d_he = lim["d_he_c"] if v.endswith("_c") else lim["d_he"]
        if not v.endswith("_a"):
            ax[1, j].axhline(d_he, c="k", ls="--", lw=0.8)
        ax[0, j].set_title(f"{v}")
        ax[0, j].legend(fontsize=7)
    for i, yl in enumerate(("J_C (lock)", "J_he (rata-rata/langkah)", "lambda (garis) / lambda_he (putus)", "selesai")):
        ax[i, 0].set_ylabel(yl)
    for a_ in ax[-1]:
        a_.set_xlabel("langkah [juta]")
    for a_ in ax.ravel():
        a_.grid(alpha=0.3)
    ax[0, 0].set_ylim(0, 40)
    fig.tight_layout()
    fig.savefig(f"{OUT}/training.png", dpi=110)
    json.dump(summ, open(f"{OUT}/training.json", "w"), indent=1)
    for k, x in summ.items():
        print(f"{k}: J_C {x['Jc']:.2f}  J_he {x['Jh'] if x['Jh'] is None else round(x['Jh'], 3)}  lam {x['lam']:.2f}  "
              f"lam_he {x['lam_he'] if x['lam_he'] is None else round(x['lam_he'], 2)}  selesai {x['reach']:.2f}")


# ----------------------------------------------------------------------------- 5. evaluasi akhir
def evalreal(prefix, procs=None):
    F.evalrl(OUT, prefix, procs, "val_best.pt")


def testset(prefixes, procs=None):
    import final_he as H
    specs = [("stanley", k) for k in F.KAK_KS] + [("rl", f"runs/{p}_s{s}/val_best.pt") for p in prefixes for s in (1, 2, 3)]
    t0 = time.time()
    with F._pool(procs) as p:
        rows = p.map(H._test_job, [(sp, i) for sp in specs for i in range(H.N_TEST)], chunksize=2)
    per = {f"{sp[0]}:{sp[1]}": F.agg([r for r in rows if r["spec"] == list(sp)]) for sp in specs}
    old = json.load(open("results/car/final_he/testset.json"))["per_spec"]
    same = {k: old[f"stanley:{k}"]["cte_rms_cm"] == per[f"stanley:{k}"]["cte_rms_cm"] and
            old[f"stanley:{k}"]["he_rms_deg"] == per[f"stanley:{k}"]["he_rms_deg"] for k in F.KAK_KS}
    prev = json.load(open(f"{OUT}/testset.json")) if os.path.exists(f"{OUT}/testset.json") else {}
    per_all = dict(prev.get("per_spec", {}), **per)
    json.dump(dict(per_spec=per_all, stanley_same_as_final_he=same, n=H.N_TEST,
                   rows=[r for r in prev.get("rows", []) if f"{r['spec'][0]}:{r['spec'][1]}" not in per] + rows),
              open(f"{OUT}/testset.json", "w"), indent=1)
    print(f"testset: {len(rows)} episode, {time.time() - t0:.0f} s; Stanley sama dengan final_he/testset.json: {same}")


# ----------------------------------------------------------------------------- laporan
def _mean3(per, cks):
    ps = [per[c] for c in cks]
    return {k: float(np.mean([x[k] for x in ps])) for k in F.METRICS} | \
           {k + "_std": float(np.std([x[k] for x in ps])) for k in F.METRICS} | \
           {"osc_max": float(max(x["osc_max"] for x in ps)), "pass_min_seed": float(min(x["pass"] for x in ps))}


def _beats(x, k1, lock_tol=0.0):
    """Target: RMS CTE < k1, RMS HE < k1, lock >= k1, lulus KAK 100 %, osc maks <= 2 deg."""
    return dict(cte=x["cte_rms_cm"] < k1["cte_rms_cm"], he=x["he_rms_deg"] < k1["he_rms_deg"],
                lock=x["lock_%"] >= k1["lock_%"] - lock_tol, pass_=x.get("pass_min_seed", x["pass"]) >= 1.0,
                osc=x["osc_max"] <= OSC_GATE)


def _row(name, r, std, extra):
    f = lambda m, d=2: f"{r[m]:.{d}f} ± {r[m + '_std']:.{d}f}" if std else f"{r[m]:.{d}f}"
    p = r["pass"] * 100
    return (f"| {name} | {f('cte_rms_cm')} | {f('he_rms_deg')} | {f('lock_%')} | {r['osc_amp_deg_>1Hz']:.2f} ({r['osc_max']:.2f}) | "
            f"{f('max_alpha_deg', 1)} | {r['steer_maks_deg']:.1f} | {p:.0f} %"
            + (f" ({r['pass_min_seed']*100:.0f} %)" if "pass_min_seed" in r else "") + f" | {extra} |")


def _yn(b):
    t = [k.rstrip("_").upper() for k, v in b.items() if not v]
    return "**ya**" if not t else "tidak (" + ", ".join(t) + ")"


def report():
    sr = json.load(open(f"{SRC}/stanley_real.json"))["per_k"]
    k1 = sr["1.0"]
    c3 = json.load(open(f"{SRC}/rl_real_car_final_c3.json"))
    cv = chosen_variant()
    hdr = ("| Kontroler | RMS CTE [cm] | RMS HE [°] | lock [%] | osc mean (maks) [°] | max \\|α\\| [°] | δ maks [°] | "
           "lulus KAK (seed terburuk) | mengalahkan Stanley k=1? |")
    L = ["# Optimasi PPO-L vs Stanley k = 1.0 (KAK): CTE dan HE detektor", "",
         "Target: RMS CTE < Stanley k=1 DAN RMS HE < Stanley k=1 (metrik detektor, sama dengan tabel KAK), lock ≥ Stanley, "
         "lulus KAK 100 %, osc maks ≤ 2°. Gagal di kolom terakhir = kriteria yang tidak terpenuhi.", "",
         f"Checkpoint `val_best.pt` dipilih di set VALIDASI (preset car_opt, {N_VAL} path, seed {VAL_SEED0}+, berpasangan dengan "
         "Stanley k = 1: syarat lulus ≥ Stanley & osc maks ≤ 2°, lalu % path CTE<Stanley DAN HE<Stanley, lalu RMS CTE). "
         f"Varian terpilih menurut validasi: **{cv}**.", "",
         "## 1. Lintasan nyata (sim preset car, 0.11 m/s, tanpa ROI, dengan noise, 10 seed noise)", "",
         "Stanley: mean ± std atas seed noise. PPO-L: mean ± std atas 3 seed training (tiap seed = rata-rata 10 seed noise).", "",
         hdr, "|---|---|---|---|---|---|---|---|---|"]
    for k in F.KAK_KS:
        L.append(_row(f"Stanley k = {k} (KAK)", sr[str(k)], True, "–"))
    m = c3["mean"]
    L.append(_row("PPO-L c3 (lama)", m, True, _yn(_beats(m, k1))))
    real, overlay = {}, []
    cols = dict(zip(VARIANTS, (("tab:orange", "s"), ("tab:green", "D"), ("tab:purple", "^"))))
    for v in VARIANTS:
        p = f"{OUT}/rl_real_{v}.json"
        if not os.path.exists(p):
            continue
        d = json.load(open(p))
        real[v] = d
        r = d["mean"]
        L.append(_row(f"{'**' if v == cv else ''}PPO-L {v}{'**' if v == cv else ''}", r, True, _yn(_beats(r, k1))))
        for ck, x in d["per_seed"].items():
            L.append(_row(f"&nbsp;&nbsp;`{ck}`", x, False, _yn(_beats(x, k1))))
        overlay.append(dict(label=f"{v.replace('car_opt_', 'opt ')}" + (" (terpilih validasi)" if v == cv else ""),
                            color=cols[v][0], marker=cols[v][1],
                            seeds=[(x["cte_rms_cm"], x["he_rms_deg"]) for x in d["per_seed"].values()],
                            mean=(r["cte_rms_cm"], r["he_rms_deg"])))
    L += ["", "Varian: " + "; ".join(f"`{v}` = {VARIANT_DESC[v]}" for v in VARIANTS) + ".", ""]

    if os.path.exists(f"{OUT}/testset.json"):
        ts = json.load(open(f"{OUT}/testset.json"))
        per = ts["per_spec"]
        t1 = per["stanley:1.0"]
        L += ["## 2. Set uji 40 path (final_he.test_paths: seed path 600000+, noise 700000+, R_min nyata 0.57–0.90 m, "
              "parameter nominal, 0.11 m/s)", "", "Nilai = rata-rata 40 episode; PPO-L mean ± std 3 seed. "
              "Pada set ini Stanley sendiri tidak lulus 100 % (path lebih sulit), jadi syarat lulus = ≥ Stanley k=1.", "",
              hdr, "|---|---|---|---|---|---|---|---|---|"]
        for k in F.KAK_KS:
            L.append(_row(f"Stanley k = {k}", per[f"stanley:{k}"], False, "–"))
        for v in VARIANTS:
            cks = [f"runs/{v}_s{s}/val_best.pt" for s in (1, 2, 3)]
            if not all(f"rl:{c}" in per for c in cks):
                continue
            r = _mean3({c: per[f"rl:{c}"] for c in cks}, cks)
            b = _beats(r, t1)
            b["pass_"] = r["pass"] >= t1["pass"]
            L.append(_row(f"{'**' if v == cv else ''}PPO-L {v}{'**' if v == cv else ''}", r, True, _yn(b)))
            for c in cks:
                x = per[f"rl:{c}"]
                b = _beats(x, t1)
                b["pass_"] = x["pass"] >= t1["pass"]
                L.append(_row(f"&nbsp;&nbsp;`{c}`", x, False, _yn(b)))
        L.append("")
    open(f"{OUT}/opt_table.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    if overlay:
        overlay.insert(0, dict(label="c3 (lama)", color="tab:red", marker="*",
                               seeds=[(x["cte_rms_cm"], x["he_rms_deg"]) for x in c3["per_seed"].values()],
                               mean=(m["cte_rms_cm"], m["he_rms_deg"])))
        F._plot_pareto(SRC, json.load(open(f"{SRC}/pareto_diagnostic.json"))["points"], overlay, png=f"{OUT}/pareto_cte_he.png",
                       title="Lintasan nyata 0.11 m/s: kurva Stanley, checkpoint lama (abu-abu, diagnostik), c3 dan varian car_opt\n"
                             "(isi = mean 3 seed, kosong = per seed; 10 seed noise)")
        print("->", f"{OUT}/opt_table.md, {OUT}/pareto_cte_he.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["identity", "dist", "costs", "training", "val_ref", "select", "evalreal", "testset", "report"])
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
    elif a.what == "training":
        training()
    elif a.what == "val_ref":
        val_ref(a.procs)
    elif a.what == "select":
        select(a.runs, a.procs)
    elif a.what == "evalreal":
        evalreal(a.runs, a.procs)
    elif a.what == "testset":
        testset([r for r in a.runs.split(",") if r], a.procs)
    else:
        report()


if __name__ == "__main__":
    main()

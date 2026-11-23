"""Training ulang untuk policy yang MENDOMINASI Stanley k = 1.0 di lintasan nyata (0.11 m/s, tanpa ROI, dengan noise):
RMS CTE < Stanley k=1 DAN RMS HE < Stanley k=1, lock >= Stanley, lulus KAK 100 %.
Run -> runs/car_he_*, hasil -> results/car/final_he/ (results/car/final/ tidak ditimpa).

  python final_he.py costs                     # batas cost di distribusi car_he (acuan Stanley k = 1.2, +15 %)
  python final_he.py val_refs                  # Stanley k 0.8/1.0/1.2 + c3 di set validasi car_he (HE_val Stanley k=1)
  bash results/car/final_he/train_sweep.sh     # 6 kombinasi x 3 seed
  python final_he.py select --runs car_he_a1   # pilih checkpoint: lulus KAK -> HE_val < HE_val(k=1) -> CTE terkecil
  python final_he.py evalrl --runs car_he_a1   # val_best.pt 3 seed di lintasan nyata (10 seed noise)
  python final_he.py report                    # tabel + dominasi + pareto_cte_he.png

Distribusi path (preset car_he): R_min NYATA per path 60 % di 0.5-0.8 m, 38 % di 0.8-1.5 m (campuran 0.7/0.3 +
busur |kappa| >= 0.8/R_min); lainnya = car_final.
Lintasan nyata TIDAK dipakai untuk training maupun pemilihan checkpoint.
"""
import argparse
import functools
import glob
import json
import os
import shutil
import time

import numpy as np

import final as F

OUT = "results/car/final_he"
SRC = "results/car/final"            # Stanley di lintasan nyata, c3, diagnostik Pareto lama
PRESET = "car_he"
VAL_SEED0 = 96_000                   # set validasi baru (terpisah dari training dan dari validasi car_final 95000+)
N_VAL = 40
# basis c3 (w_dact 100, w_e 2, e_ref 0.03, psi_ref 10); sapuan (w_psi, w_alpha) x w_e
COMBOS = {"a1": dict(w_psi=2, w_alpha=2, w_e=2.0), "a2": dict(w_psi=3, w_alpha=4, w_e=2.0), "a3": dict(w_psi=4, w_alpha=6, w_e=2.0),
          "b1": dict(w_psi=2, w_alpha=2, w_e=1.5), "b2": dict(w_psi=3, w_alpha=4, w_e=1.5), "b3": dict(w_psi=4, w_alpha=6, w_e=1.5)}
VARIANTS = tuple(f"car_he_{c}" for c in COMBOS)
C3 = "car_final_c3"


# ----------------------------------------------------------------------------- batas cost
def costs(procs=None, n_ep=200, margin=0.15):
    from optionB import _cost_job
    specs = [("stanley", k) for k in F.KAK_KS] + [("rl", f"runs/{C3}_s{s}/val_best.pt") for s in (1, 2, 3)]
    t0 = time.time()
    with F._pool(procs) as p:
        rows = p.map(_cost_job, [(sp, i, PRESET) for sp in specs for i in range(n_ep)], chunksize=4)
    print(f"cost: {len(rows)} episode, {time.time() - t0:.0f} s")
    summ = {}
    for sp in specs:
        rs = [r for r in rows if r["spec"] == list(sp)]
        summ[f"{sp[0]}:{sp[1]}"] = dict(Jc=float(np.mean([r["Jc"] for r in rs])), Je=float(np.mean([r["Je"] for r in rs])),
                                        reached=float(np.mean([r["reached"] for r in rs])))
    ref = "stanley:1.2"        # sama dengan results/car/final (aturan "selesai tertinggi" memberi d_e = 0, lihat sweep_plan.md)
    d_c, d_e = round(summ[ref]["Jc"] * (1 + margin), 1), round(summ[ref]["Je"] * (1 + margin), 1)
    json.dump(dict(summary=summ, ref=ref, cost_limit=d_c, cost_limit_e=d_e, margin=margin, preset=PRESET, rows=rows),
              open(f"{OUT}/costs_{PRESET}.json", "w"), indent=1)
    for k, s in summ.items():
        print(f"{k:36s} J_C {s['Jc']:6.1f}  J_E {s['Je']:7.1f}  selesai {s['reached']:.2f}")
    print(f"acuan {ref} -> d = {d_c}, d_e = {d_e}")


# ----------------------------------------------------------------------------- validasi & pemilihan
def _val_job(args):
    ck, seed = args
    from car_env import CarEnv, PiStanley, run_car_episode
    from config import PRESETS
    from controllers import RLPolicy
    from evaluate_car import kak
    env = CarEnv(PRESETS[PRESET]())
    ctl = PiStanley(k=float(ck.split(":")[1])) if ck.startswith("stanley:") else RLPolicy(ck)
    m = kak(run_car_episode(env, ctl, seed=VAL_SEED0 + seed))
    return dict(ck=ck, seed=seed, passed=bool(m["kak_lulus"] and m["selesai"]), osc=m["osc_amp_deg_>1Hz"],
                cte=m["cte_rms_cm"], he=m["he_rms_deg"], lock=m["lock_%"])


def val_refs(procs=None):
    refs = [f"stanley:{k}" for k in F.KAK_KS] + [f"runs/{C3}_s{s}/val_best.pt" for s in (1, 2, 3)]
    with F._pool(procs) as p:
        rows = p.map(_val_job, [(ck, i) for ck in refs for i in range(N_VAL)], chunksize=2)
    res = {ck: F.val_score([x for x in rows if x["ck"] == ck]) for ck in refs}
    json.dump(dict(scores=res, rows=rows), open(f"{OUT}/val_refs.json", "w"), indent=1)
    for ck, v in res.items():
        print(f"  {ck:36s} lulus {v['pass_rate']*100:5.1f} %  CTE {v['cte']:.2f}  HE {v['he']:.2f}  osc {v['osc']:.2f}")


def he_k1_val():
    return json.load(open(f"{OUT}/val_refs.json"))["scores"]["stanley:1.0"]["he"]


def sel_key(s, he_ref):
    """lulus KAK (pass rate tertinggi) -> HE_val < HE_val(Stanley k=1) -> CTE_val terkecil."""
    return (round(s["pass_rate"], 6), s["he"] < he_ref, -s["cte"])


def select(prefix, procs=None):
    he_ref = he_k1_val()
    rep = dict(he_val_stanley_k1=he_ref)
    for s in (1, 2, 3):
        d = f"runs/{prefix}_s{s}"
        cks = sorted(glob.glob(f"{d}/ckpt_*.pt")) + [f"{d}/best.pt", f"{d}/last.pt"]
        t0 = time.time()
        with F._pool(procs) as p:
            rows = p.map(_val_job, [(ck, i) for ck in cks for i in range(N_VAL)], chunksize=2)
        sc = {ck: F.val_score([x for x in rows if x["ck"] == ck]) for ck in cks}
        best = max(cks, key=lambda c: sel_key(sc[c], he_ref))
        shutil.copyfile(best, f"{d}/val_best.pt")
        rep[f"s{s}"] = dict(scores=sc, chosen=best, rows=rows)
        b = sc[best]
        print(f"{d}: {len(cks)} kandidat, {time.time() - t0:.0f} s -> {os.path.basename(best)} (lulus {b['pass_rate']*100:.0f} %, "
              f"HE_val {b['he']:.2f} vs k=1 {he_ref:.2f}, CTE_val {b['cte']:.2f}, osc {b['osc']:.2f})", flush=True)
    json.dump(rep, open(f"{OUT}/val_select_{prefix}.json", "w"), indent=1)


# ----------------------------------------------------------------------------- laporan
def report():
    k1 = json.load(open(f"{SRC}/stanley_real.json"))["per_k"]["1.0"]
    c3 = json.load(open(f"{SRC}/rl_real_{C3}.json"))
    he_ref = he_k1_val()
    L = ["# Training ulang untuk dominasi atas Stanley k = 1.0 (lintasan nyata, 0.11 m/s, tanpa ROI, dengan noise)", "",
         "Preset `car_he`: R_min nyata per path 60 % di 0.5–0.8 m, 38 % di 0.8–1.5 m (lainnya = car_final). Basis c3 (w_dact 100). "
         "Checkpoint dipilih di set validasi path acak car_he (seed 96000+, 40 episode): lulus KAK, lalu HE_val < HE_val(Stanley k=1) "
         f"= {he_ref:.2f}°, lalu CTE_val terkecil. Lintasan nyata: 10 seed noise; mean ± std 3 seed training.", "",
         f"**Mendominasi k = 1.0** = RMS CTE < {k1['cte_rms_cm']:.2f} cm DAN RMS HE < {k1['he_rms_deg']:.2f}° DAN lock ≥ "
         f"{k1['lock_%']:.2f} % DAN lulus KAK 100 % semua seed.", "",
         "| Kontroler | w_psi / w_alpha / w_e | val: lulus / HE / CTE | RMS CTE [cm] | RMS HE [°] | max \\|α\\| [°] | lock [%] | "
         "osc mean (maks) [°] | δ maks [°] | lulus KAK (seed terburuk) | ΔCTE vs c3 [cm] | mendominasi k=1 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    L.append(f"| Stanley k = 1.0 | – | – | {k1['cte_rms_cm']:.2f} ± {k1['cte_rms_cm_std']:.2f} | {k1['he_rms_deg']:.2f} ± "
             f"{k1['he_rms_deg_std']:.2f} | {k1['max_alpha_deg']:.1f} | {k1['lock_%']:.2f} | {k1['osc_amp_deg_>1Hz']:.2f} "
             f"({k1['osc_max']:.2f}) | {k1['steer_maks_deg']:.1f} | 100 % | – | – |")
    m = c3["mean"]
    L.append(f"| PPO-L c3 (lama) | 1 / 1 / 2 | – | {m['cte_rms_cm']:.2f} ± {m['cte_rms_cm_std']:.2f} | {m['he_rms_deg']:.2f} ± "
             f"{m['he_rms_deg_std']:.2f} | {m['max_alpha_deg']:.1f} | {m['lock_%']:.2f} | {m['osc_amp_deg_>1Hz']:.2f} ({m['osc_max']:.2f}) | "
             f"{m['steer_maks_deg']:.1f} | {m['pass']*100:.0f} % ({m['pass_min_seed']*100:.0f} %) | 0 | tidak |")
    res, overlay = {}, []
    markers = dict(zip(VARIANTS, ("o", "s", "D", "P", "X", "^")))
    colors = dict(zip(VARIANTS, ("tab:orange", "tab:green", "tab:purple", "tab:brown", "tab:pink", "tab:olive")))
    for v in VARIANTS:
        p = f"{OUT}/rl_real_{v}.json"
        if not os.path.exists(p):
            continue
        d = json.load(open(p))
        r = d["mean"]
        sel = json.load(open(f"{OUT}/val_select_{v}.json"))
        vs = [sel[f"s{s}"]["scores"][sel[f"s{s}"]["chosen"]] for s in (1, 2, 3)]
        vm = {k: float(np.mean([x[k] for x in vs])) for k in ("pass_rate", "he", "cte")}
        dom = bool(r["cte_rms_cm"] < k1["cte_rms_cm"] and r["he_rms_deg"] < k1["he_rms_deg"]
                   and r["lock_%"] >= k1["lock_%"] and r["pass_min_seed"] >= 1.0)
        seed_dom = [bool(x["cte_rms_cm"] < k1["cte_rms_cm"] and x["he_rms_deg"] < k1["he_rms_deg"] and x["lock_%"] >= k1["lock_%"]
                         and x["pass"] >= 1.0) for x in d["per_seed"].values()]
        res[v] = dict(real=r, val=vm, dominates_k1=dom, seed_dominates_k1=seed_dom, ckpts=[sel[f"s{s}"]["chosen"] for s in (1, 2, 3)],
                      dcte_vs_c3=r["cte_rms_cm"] - m["cte_rms_cm"])
        c = COMBOS[v.split("_")[-1]]
        L.append(f"| PPO-L {v} | {c['w_psi']} / {c['w_alpha']} / {c['w_e']} | {vm['pass_rate']*100:.0f} % / {vm['he']:.2f} / {vm['cte']:.2f} | "
                 f"{r['cte_rms_cm']:.2f} ± {r['cte_rms_cm_std']:.2f} | {r['he_rms_deg']:.2f} ± {r['he_rms_deg_std']:.2f} | "
                 f"{r['max_alpha_deg']:.1f} | {r['lock_%']:.2f} | {r['osc_amp_deg_>1Hz']:.2f} ({r['osc_max']:.2f}) | {r['steer_maks_deg']:.1f} | "
                 f"{r['pass']*100:.0f} % ({r['pass_min_seed']*100:.0f} %) | {res[v]['dcte_vs_c3']:+.2f} | "
                 f"{'**ya**' if dom else 'tidak'} (per seed: {sum(seed_dom)}/3) |")
        overlay.append(dict(label=f"{v.replace('car_he_', 'he ')}{' - dominasi k=1' if dom else ''}", color=colors[v], marker=markers[v],
                            seeds=[(x["cte_rms_cm"], x["he_rms_deg"]) for x in d["per_seed"].values()],
                            mean=(r["cte_rms_cm"], r["he_rms_deg"])))
    overlay.insert(0, dict(label="c3 (lama)", color="tab:red", marker="*",
                           seeds=[(x["cte_rms_cm"], x["he_rms_deg"]) for x in c3["per_seed"].values()],
                           mean=(m["cte_rms_cm"], m["he_rms_deg"])))
    doms = [v for v in res if res[v]["dominates_k1"]]
    L += ["", f"Validasi (`val_refs.json`): HE_val Stanley k = 1.0 = {he_ref:.2f}°.", "",
          f"**Varian yang mendominasi Stanley k = 1.0 (mean 3 seed): {', '.join(doms) if doms else 'TIDAK ADA'}.**"]
    for v in doms:
        L.append(f"- {v}: CTE dikorbankan vs c3 {res[v]['dcte_vs_c3']:+.2f} cm; checkpoint: " + ", ".join(f"`{c}`" for c in res[v]["ckpts"]))
    json.dump(dict(results=res, k1=k1, he_val_k1=he_ref), open(f"{OUT}/final_he.json", "w"), indent=1)
    open(f"{OUT}/final_he_table.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    F._plot_pareto(SRC, json.load(open(f"{SRC}/pareto_diagnostic.json"))["points"], overlay, png=f"{OUT}/pareto_cte_he.png",
                   title="Lintasan nyata 0.11 m/s: kurva Stanley, checkpoint lama (diagnostik), c3 dan varian car_he\n"
                         "(isi = mean 3 seed, kosong = per seed; 10 seed noise)")
    print("->", f"{OUT}/final_he_table.md, final_he.json, pareto_cte_he.png")


def diag(procs=None, seeds=(0, 1, 2, 3, 4)):
    """DIAGNOSTIK SAJA (bukan pemilihan, tidak diekspor): semua checkpoint car_he_* di lintasan nyata. Menjawab apakah
    training car_he menghasilkan checkpoint yang mendominasi Stanley k = 1, dan apakah skor validasi bisa mengenalinya."""
    cks = sorted(glob.glob("runs/car_he_*_s*/ckpt_*.pt")) + sorted(glob.glob("runs/car_he_*_s*/best.pt")) + \
        sorted(glob.glob("runs/car_he_*_s*/last.pt"))
    cks = [c.replace("\\", "/") for c in cks]
    t0 = time.time()
    with F._pool(procs) as p:
        rows = p.map(F._real_job, [(("rl", ck), s) for ck in cks for s in seeds], chunksize=2)
    real = {ck: F.agg([r for r in rows if r["spec"][1] == ck]) for ck in cks}
    k1 = json.load(open(f"{SRC}/stanley_real.json"))["per_k"]["1.0"]
    dom = lambda x: x["cte_rms_cm"] < k1["cte_rms_cm"] and x["he_rms_deg"] < k1["he_rms_deg"] and x["lock_%"] >= k1["lock_%"] \
        and x["pass"] >= 1.0
    val = {}
    for v in VARIANTS:
        sel = json.load(open(f"{OUT}/val_select_{v}.json"))
        for s in (1, 2, 3):
            for ck, sc in sel[f"s{s}"]["scores"].items():
                val[ck.replace("\\", "/")] = sc
    hits = sorted([c for c in cks if dom(real[c])], key=lambda c: real[c]["he_rms_deg"])
    he_r = np.array([real[c]["he_rms_deg"] for c in cks if c in val])
    he_v = np.array([val[c]["he"] for c in cks if c in val])
    ct_r = np.array([real[c]["cte_rms_cm"] for c in cks if c in val])
    ct_v = np.array([val[c]["cte"] for c in cks if c in val])
    rep = dict(n=len(cks), n_dominate=len(hits), dominating={c: dict(real=real[c], val=val.get(c)) for c in hits},
               corr_he_val_real=float(np.corrcoef(he_v, he_r)[0, 1]), corr_cte_val_real=float(np.corrcoef(ct_v, ct_r)[0, 1]),
               real=real, seeds=seeds)
    json.dump(rep, open(f"{OUT}/diag_all_ckpts_real.json", "w"), indent=1)
    print(f"diag: {len(cks)} checkpoint, {len(rows)} episode, {time.time() - t0:.0f} s")
    print(f"mendominasi Stanley k=1 (5 seed noise, lulus 100 %): {len(hits)} dari {len(cks)}")
    print(f"korelasi validasi vs nyata (antar checkpoint): HE {rep['corr_he_val_real']:.2f}, CTE {rep['corr_cte_val_real']:.2f}")
    for c in hits[:15]:
        x, vv = real[c], val.get(c, {})
        print(f"  {c:42s} nyata CTE {x['cte_rms_cm']:.2f} HE {x['he_rms_deg']:.2f} osc maks {x['osc_max']:.2f} | "
              f"val lulus {vv.get('pass_rate', float('nan'))*100:.0f} % HE {vv.get('he', float('nan')):.2f} CTE {vv.get('cte', float('nan')):.2f}")


# ----------------------------------------------------------------------------- aturan alternatif + set uji baru
OSC_VAL_MAX = 2.0           # osilasi maks per episode validasi [deg]
TEST_PATH_SEED0, TEST_NOISE_SEED0, N_TEST = 600_000, 700_000, 40     # seed BARU (tidak dipakai di training/validasi/diagnostik)
TEST_R = (0.55, 0.9)        # R_min NYATA per path [m]
TEST_LEN = (2.5, 3.5)       # panjang path [m] (tanpa lead-in 0.3 m)


def alt_select():
    """Aturan alternatif (dirumuskan SETELAH diagnostik diag.md; hanya memakai data validasi tersimpan):
    syarat lulus_val >= lulus_val(Stanley k=1) DAN osc maks validasi <= 2 deg, lalu HE_val < HE_val(Stanley k=1), lalu CTE_val
    terkecil. Varian dipilih dari validasi: jumlah seed yang memenuhi semua syarat, lalu rata-rata CTE_val terkecil.
    Checkpoint pilihan disalin ke runs/<run>/val_alt.pt (val_best.pt tidak diubah)."""
    refs = json.load(open(f"{OUT}/val_refs.json"))["scores"]["stanley:1.0"]
    pk1, hk1 = refs["pass_rate"], refs["he"]
    rep = dict(rule=f"lulus_val >= {pk1:.3f} & osc_max_val <= {OSC_VAL_MAX} -> HE_val < {hk1:.2f} -> CTE_val", variants={})
    for v in VARIANTS:
        sel = json.load(open(f"{OUT}/val_select_{v}.json"))
        seeds = []
        for s in (1, 2, 3):
            rows = sel[f"s{s}"]["rows"]
            cands = {}
            for ck in sorted({r["ck"] for r in rows}):
                rr = [r for r in rows if r["ck"] == ck]
                sc = F.val_score(rr)
                sc["osc_max"] = float(np.nanmax([r["osc"] for r in rr]))
                sc["gate"] = bool(sc["pass_rate"] >= pk1 and sc["osc_max"] <= OSC_VAL_MAX)
                sc["he_ok"] = bool(sc["he"] < hk1)
                cands[ck.replace("\\", "/")] = sc
            best = max(cands, key=lambda c: (cands[c]["gate"], cands[c]["he_ok"], -cands[c]["cte"]))
            b = cands[best]
            seeds.append(dict(ckpt=best, ok=bool(b["gate"] and b["he_ok"]), **b))
        n_ok = sum(x["ok"] for x in seeds)
        rep["variants"][v] = dict(seeds=seeds, n_ok=n_ok, cte_val_mean=float(np.mean([x["cte"] for x in seeds])))
        print(f"{v}: {n_ok}/3 seed memenuhi semua syarat | " + " | ".join(
            f"s{i + 1} {os.path.basename(x['ckpt'])} lulus {x['pass_rate']*100:.0f} % osc_max {x['osc_max']:.2f} HE {x['he']:.2f} "
            f"CTE {x['cte']:.2f}{'' if x['ok'] else ' (TIDAK MEMENUHI)'}" for i, x in enumerate(seeds)))
    best_v = max(VARIANTS, key=lambda v: (rep["variants"][v]["n_ok"], -rep["variants"][v]["cte_val_mean"]))
    rep["chosen_variant"] = best_v
    for i, x in enumerate(rep["variants"][best_v]["seeds"]):
        shutil.copyfile(x["ckpt"], f"runs/{best_v}_s{i + 1}/val_alt.pt")
    json.dump(rep, open(f"{OUT}/alt_select.json", "w"), indent=1)
    print(f"varian terpilih (validasi): {best_v} -> runs/{best_v}_s*/val_alt.pt")


@functools.lru_cache(maxsize=1)
def test_paths():
    """40 path uji baru: R_min NYATA (1/max|kappa| setelah perataan) di TEST_R, panjang TEST_LEN, stiker berfase acak."""
    from car_model import random_car_path
    out = []
    for i in range(N_TEST):
        rng = np.random.default_rng(TEST_PATH_SEED0 + i)
        while True:
            p = random_car_path(rng, rng.uniform(*TEST_R), TEST_LEN, k_lo_frac=0.8)
            r = 1.0 / np.max(np.abs(np.gradient(np.unwrap(p.heading), p.s)))
            if TEST_R[0] <= r <= TEST_R[1]:
                break
        out.append((p, float(rng.uniform(0, 0.0855)), r))
    return out


def _test_job(args):
    spec, i = args
    from car_env import CarEnv, PiStanley, run_car_episode
    from config import PRESETS
    from controllers import RLPolicy
    from evaluate_car import kak
    p, s0, _ = test_paths()[i]
    if spec[0] == "stanley":
        cfg, ctl = PRESETS["car"](dash_period=0.0855), PiStanley(k=float(spec[1]))
    else:
        cfg, ctl = PRESETS["car_train"](dash_period=0.0855), RLPolicy(spec[1])
    env = CarEnv(cfg, eval_mode=True, track=p, dash_s0=s0, v_override=F.V_REAL)      # parameter nominal, noise nominal
    m = kak(run_car_episode(env, ctl, seed=TEST_NOISE_SEED0 + i))
    m["pass"] = bool(m["kak_lulus"] and m["selesai"])
    return dict(spec=list(spec), path=i, **m)


def testset(procs=None):
    alt = json.load(open(f"{OUT}/alt_select.json"))
    v = alt["chosen_variant"]
    new = [f"runs/{v}_s{s}/val_alt.pt" for s in (1, 2, 3)]
    c3 = [f"runs/{C3}_s{s}/val_best.pt" for s in (1, 2, 3)]
    specs = [("stanley", k) for k in F.KAK_KS] + [("rl", c) for c in c3 + new]
    paths = test_paths()
    rr = [x[2] for x in paths]
    print(f"set uji: {N_TEST} path, R_min nyata {min(rr):.2f}-{max(rr):.2f} m (median {np.median(rr):.2f}), "
          f"panjang {min(x[0].s[-1] for x in paths):.2f}-{max(x[0].s[-1] for x in paths):.2f} m (termasuk lead-in 0.3)")
    t0 = time.time()
    with F._pool(procs) as p:
        rows = p.map(_test_job, [(sp, i) for sp in specs for i in range(N_TEST)], chunksize=2)
    print(f"testset: {len(rows)} episode, {time.time() - t0:.0f} s")
    per = {f"{sp[0]}:{sp[1]}": F.agg([r for r in rows if r["spec"] == list(sp)]) for sp in specs}

    def mean3(cks):
        ps = [per[f"rl:{c}"] for c in cks]
        return {k: float(np.mean([x[k] for x in ps])) for k in F.METRICS} | \
               {k + "_std": float(np.std([x[k] for x in ps])) for k in F.METRICS} | \
               {"osc_max": float(max(x["osc_max"] for x in ps)), "pass_min_seed": float(min(x["pass"] for x in ps))}
    k1 = per["stanley:1.0"]
    dom = lambda x: bool(x["cte_rms_cm"] < k1["cte_rms_cm"] and x["he_rms_deg"] < k1["he_rms_deg"]
                         and x["pass"] >= k1["pass"] and x["lock_%"] >= k1["lock_%"])
    res = dict(paths=dict(seed0=TEST_PATH_SEED0, noise_seed0=TEST_NOISE_SEED0, n=N_TEST, r_min=rr), variant=v,
               per_spec=per, new_mean=mean3(new), c3_mean=mean3(c3), rows=rows,
               dominates_k1=dict(new_mean=dom(mean3(new)), new_per_seed=[dom(per[f"rl:{c}"]) for c in new],
                                 c3_mean=dom(mean3(c3)), c3_per_seed=[dom(per[f"rl:{c}"]) for c in c3]))
    json.dump(res, open(f"{OUT}/testset.json", "w"), indent=1)

    def line(name, r, std=False, extra=""):
        f = lambda m, d=2: (f"{r[m]:.{d}f} ± {r[m + '_std']:.{d}f}" if std else f"{r[m]:.{d}f}")
        return (f"| {name} | {f('cte_rms_cm')} | {f('cte_maks_cm', 1)} | {f('he_rms_deg')} | {f('max_alpha_deg', 1)} | {f('lock_%')} | "
                f"{r['osc_amp_deg_>1Hz']:.2f} ({r['osc_max']:.2f}) | {r['steer_maks_deg']:.1f} | {r['pass']*100:.0f} % | {extra} |")
    L = ["# Set uji baru: konfirmasi pilihan aturan alternatif (data yang belum pernah dipakai)", "",
         f"{N_TEST} path acak, seed path {TEST_PATH_SEED0}+ dan seed noise {TEST_NOISE_SEED0}+ (tidak dipakai di training, validasi, "
         f"maupun diagnostik). R_min nyata per path {min(rr):.2f}–{max(rr):.2f} m (median {np.median(rr):.2f}), panjang "
         f"{TEST_LEN[0]}–{TEST_LEN[1]} m + lead-in 0.3 m, v_real {F.V_REAL} m/s, parameter & noise nominal (sama dengan evaluasi lintasan "
         "nyata), tanpa ROI. Nilai = rata-rata 40 episode; PPO-L mean ± std 3 seed training.", "",
         f"Aturan pilihan (validasi saja, dirumuskan setelah diagnostik): {alt['rule']}. Varian terpilih: **{v}**.", "",
         f"Mendominasi Stanley k = 1.0 = RMS CTE < {k1['cte_rms_cm']:.2f} DAN RMS HE < {k1['he_rms_deg']:.2f} DAN lulus ≥ "
         f"{k1['pass']*100:.0f} % DAN lock ≥ {k1['lock_%']:.2f} %.", "",
         "| Kontroler | RMS CTE [cm] | CTE maks [cm] | RMS HE [°] | max \\|α\\| [°] | lock [%] | osc mean (maks) [°] | δ maks [°] | lulus | mendominasi k=1 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for k in F.KAK_KS:
        L.append(line(f"Stanley k = {k}", per[f"stanley:{k}"], extra="–"))
    L.append(line("PPO-L c3 (mean 3 seed)", mean3(c3), True, "**ya**" if res["dominates_k1"]["c3_mean"] else "tidak"))
    for c, d in zip(c3, res["dominates_k1"]["c3_per_seed"]):
        L.append(line(f"&nbsp;&nbsp;{c}", per[f"rl:{c}"], extra="ya" if d else "tidak"))
    L.append(line(f"**PPO-L {v} (mean 3 seed)**", mean3(new), True, "**ya**" if res["dominates_k1"]["new_mean"] else "**tidak**"))
    for c, d in zip(new, res["dominates_k1"]["new_per_seed"]):
        L.append(line(f"&nbsp;&nbsp;{c}", per[f"rl:{c}"], extra="ya" if d else "tidak"))
    open(f"{OUT}/testset.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["costs", "val_refs", "select", "evalrl", "report", "diag", "alt_select", "testset"])
    ap.add_argument("--runs", default="car_he_a1")
    ap.add_argument("--procs", type=int, default=None)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.what == "costs":
        costs(a.procs)
    elif a.what == "val_refs":
        val_refs(a.procs)
    elif a.what == "select":
        select(a.runs, a.procs)
    elif a.what == "evalrl":
        F.evalrl(OUT, a.runs, a.procs)
    elif a.what == "diag":
        diag(a.procs)
    elif a.what == "alt_select":
        alt_select()
    elif a.what == "testset":
        testset(a.procs)
    else:
        report()


if __name__ == "__main__":
    main()

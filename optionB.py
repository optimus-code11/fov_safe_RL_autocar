"""Opsi B: uji kondisi di mana batasan visibilitas aktif, hanya dengan kenop mobil (kecepatan, ROI deteksi, delay buatan).
Hasil -> results/car/optionB/, run -> runs/car_B_*.

  python optionB.py sweep                  # 54 skenario x Stanley k 0.5..4 (lintasan nyata 36 stiker, dengan noise)
  python optionB.py costs                  # J_C / J_E kontroler acuan di distribusi training Opsi B -> batas feasible
  python optionB.py select --runs car_B    # pilih checkpoint di set validasi path acak (bukan lintasan nyata)
  python optionB.py evalrl --runs car_B    # PPO-L di semua 54 skenario, mean +- std 3 seed
  python optionB.py report                 # tabel + heatmap + rekomendasi

Skenario: v_real {0.11, 0.20, 0.30} x ROI {penuh, |Y|<=0.25, |Y|<=0.15, |Y|<=0.10, X<=0.60, X<=0.45} x delay {0, 1, 2}.
"Lulus" = analyze_run.kak_check lulus DAN episode selesai (stiker terakhir tercapai). Kehilangan garis = lock < 95 % atau
tidak selesai.
"""
import argparse
import glob
import json
import os
import time

import numpy as np

OUT = "results/car/optionB"
TRACK = "photo36@0.003"
PERIOD = 0.0855
SPEEDS = (0.11, 0.20, 0.30)
ROIS = {"penuh": (None, None, None), "Y<=0.25": (0.25, None, None), "Y<=0.15": (0.15, None, None),
        "Y<=0.10": (0.10, None, None), "X<=0.60": (None, None, 0.60), "X<=0.45": (None, None, 0.45)}
DELAYS = (0, 1, 2)
# pelengkap (di luar daftar yang diminta): ROI yang membatasi DUA stiker terdekat yang dipakai _finish()
ROIS_EXTRA = {"Y<=0.06": (0.06, None, None), "Y<=0.04": (0.04, None, None), "X<=0.30": (None, None, 0.30),
              "X>=0.25": (None, 0.25, None), "X>=0.35": (None, 0.35, None)}
DELAYS_EXTRA = (0, 2, 4)
ALL_ROIS = {**ROIS, **ROIS_EXTRA}
KS = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)
NOISE_SEEDS = (0, 1, 2, 3, 4)
NO_NOISE = dict(noise_pos=0.0, noise_dir_deg=0.0, spike_prob=0.0, v_fluct_std=0.0)


def scen_kw(roi, delay):
    yh, x0, x1 = ALL_ROIS[roi]
    return dict(roi_y_half_m=yh, roi_x_min_m=x0, roi_x_max_m=x1, extra_delay_frames=delay, dash_period=PERIOD)


def run_episode_real(spec, v, roi, delay, seed, noise=True):
    from car_env import PiStanley, run_car_episode
    from config import PRESETS
    from controllers import RLPolicy
    from validate_car import real_track_env
    kw = scen_kw(roi, delay)
    if not noise:
        kw.update(NO_NOISE)
    if spec[0] == "stanley":
        cfg, ctl = PRESETS["car"](**kw), PiStanley(k=float(spec[1]))
    else:
        cfg, ctl = PRESETS["car_train"](**kw), RLPolicy(spec[1])
    env = real_track_env(cfg, track_mode=TRACK, v_override=v)
    return run_car_episode(env, ctl, seed=seed)


def _job(args):
    spec, v, roi, delay, seed = args
    from evaluate_car import kak
    lg = run_episode_real(spec, v, roi, delay, seed)
    m = kak(lg)
    m["pass"] = bool(m["kak_lulus"] and m["selesai"])
    return dict(spec=list(spec), v=v, roi=roi, delay=delay, seed=seed, **m)


def scenarios(extra=False):
    if extra:
        return [(v, roi, d) for v in SPEEDS for roi in ROIS_EXTRA for d in DELAYS_EXTRA]
    return [(v, roi, d) for v in SPEEDS for roi in ROIS for d in DELAYS]


def summarize(rows):
    keys = ("cte_rms_cm", "steer_maks_deg", "osc_amp_deg_>1Hz", "lock_%", "selesai", "pass", "true_ct_rms_cm")
    return {k: float(np.mean([float(r[k]) for r in rows])) for k in keys} | \
           {k + "_std": float(np.std([float(r[k]) for r in rows])) for k in keys}


# ----------------------------------------------------------------------------- 2. sapuan Stanley
def sweep(out, procs=None, extra=False):
    from multiprocessing import Pool
    jobs = [(("stanley", k), v, roi, d, s) for (v, roi, d) in scenarios(extra) for k in KS for s in NOISE_SEEDS]
    t0 = time.time()
    with Pool(procs or os.cpu_count()) as pool:
        rows = pool.map(_job, jobs, chunksize=4)
    print(f"sapuan: {len(jobs)} episode, {time.time() - t0:.0f} s")
    res = {}
    for (v, roi, d) in scenarios(extra):
        sk = f"{v}|{roi}|{d}"
        per_k = {k: summarize([r for r in rows if r["v"] == v and r["roi"] == roi and r["delay"] == d
                               and r["spec"][1] == k]) for k in KS}
        best = max(KS, key=lambda k: (round(per_k[k]["pass"], 6), -per_k[k]["cte_rms_cm"]))
        res[sk] = dict(per_k={str(k): per_k[k] for k in KS}, best_k=best, best=per_k[best], k1=per_k[1.0])
    json.dump(dict(scenarios=res, rows=rows), open(os.path.join(out, "stanley_sweep_extra.json" if extra else "stanley_sweep.json"), "w"), indent=1)
    return res


# ----------------------------------------------------------------------------- 3. training
def _cost_job(args):
    spec, seed, preset = args
    from car_env import CarEnv
    from config import PRESETS
    from evaluate_car import make_controller
    env = CarEnv(PRESETS[preset](e_max=0.04))
    ctl = make_controller(spec)
    obs, info = env.reset(seed=70_000 + seed)
    Jc = Je = 0.0
    done = False
    n = 0
    while not done:
        cmd = float(np.clip(ctl.act(obs)[0], -1, 1)) * env.delta_max_nom if hasattr(ctl, "act") else float(ctl(env))
        obs, r, te, tr, info = env.step_delta(cmd)
        Jc += info["cost"]
        Je += info["cost_e"]
        n += 1
        done = te or tr
    return dict(spec=list(spec), seed=seed, Jc=Jc, Je=Je, reached=bool(info["reached"]), steps=n)


def variant_preset(prefix):
    """Preset distribusi training/validasi per varian run (car_B -> car_B, car_B_ext -> car_B_ext)."""
    return "car_B_ext" if prefix.startswith("car_B_ext") else "car_B"


def costs(out, procs=None, n_ep=200, margin=0.15, preset="car_B"):
    """J_C/J_E di distribusi training Opsi B untuk kontroler acuan; batas = pasangan dari kontroler dengan tingkat
    selesai tertinggi + margin (cara yang sama dengan results/car/feasible)."""
    from multiprocessing import Pool
    sw = json.load(open(os.path.join(out, "stanley_sweep.json")))["scenarios"]
    if preset == "car_B_ext":
        sw = {**sw, **json.load(open(os.path.join(out, "stanley_sweep_extra.json")))["scenarios"]}
    ks = sorted({v["best_k"] for v in sw.values()})
    specs = [("stanley", float(k)) for k in sorted(set(ks) | {1.0})] + \
            [("rl", f"runs/car_v2abs_feas_s{s}/best.pt") for s in (1, 2, 3)]
    jobs = [(sp, i, preset) for sp in specs for i in range(n_ep)]
    t0 = time.time()
    with Pool(procs or os.cpu_count()) as pool:
        rows = pool.map(_cost_job, jobs, chunksize=4)
    print(f"cost: {len(jobs)} episode, {time.time() - t0:.0f} s")
    summ = {}
    for sp in specs:
        rs = [r for r in rows if r["spec"] == list(sp)]
        summ[f"{sp[0]}:{sp[1]}"] = dict(Jc=float(np.mean([r["Jc"] for r in rs])), Je=float(np.mean([r["Je"] for r in rs])),
                                        reached=float(np.mean([r["reached"] for r in rs])),
                                        steps=float(np.mean([r["steps"] for r in rs])))
    ref = max(summ, key=lambda k: summ[k]["reached"])
    d_c, d_e = round(summ[ref]["Jc"] * (1 + margin), 1), round(summ[ref]["Je"] * (1 + margin), 1)
    json.dump(dict(summary=summ, ref=ref, cost_limit=d_c, cost_limit_e=d_e, margin=margin, preset=preset,
                   rows=rows), open(os.path.join(out, f"costs_training_dist_{preset}.json"), "w"), indent=1)
    for k, s in summ.items():
        print(f"{k:36s} J_C {s['Jc']:6.1f}  J_E {s['Je']:7.1f}  selesai {s['reached']:.2f}  langkah {s['steps']:.0f}")
    print(f"acuan {ref} -> d = {d_c}, d_e = {d_e}")
    return d_c, d_e


def _val_job(args):
    ck, seed, preset = args
    from car_env import CarEnv, PiStanley, run_car_episode
    from config import PRESETS
    from controllers import RLPolicy
    from evaluate_car import kak
    env = CarEnv(PRESETS[preset]())                         # DR penuh varian, seed validasi terpisah
    ctl = PiStanley(k=float(ck.split(":")[1])) if ck.startswith("stanley:") else RLPolicy(ck)
    lg = run_car_episode(env, ctl, seed=90_000 + seed)
    m = kak(lg)
    return dict(ck=ck, seed=seed, cte=m["cte_rms_cm"], passed=bool(m["kak_lulus"] and m["selesai"]))


def select(out, prefix, procs=None, n_val=60):
    """Pilih checkpoint per seed di set validasi path acak (seed 90000+, terpisah dari training & evaluasi).
    Skor = % lulus (KAK + selesai), lalu RMS CTE. Kandidat: ckpt_*.pt + best.pt + last.pt."""
    from multiprocessing import Pool
    import shutil
    rep = {}
    for s in (1, 2, 3):
        d = f"runs/{prefix}_s{s}"
        cks = sorted(glob.glob(f"{d}/ckpt_*.pt")) + [f"{d}/best.pt", f"{d}/last.pt"]
        t0 = time.time()
        with Pool(procs or os.cpu_count()) as pool:
            rows = pool.map(_val_job, [(ck, i, variant_preset(prefix)) for ck in cks for i in range(n_val)], chunksize=4)
        sc = {}
        for ck in cks:
            r = [x for x in rows if x["ck"] == ck]
            sc[ck] = dict(pass_rate=float(np.mean([x["passed"] for x in r])), cte=float(np.nanmean([x["cte"] for x in r])))
        best = max(cks, key=lambda c: (round(sc[c]["pass_rate"], 6), -sc[c]["cte"]))
        shutil.copyfile(best, f"{d}/val_best.pt")
        rep[f"s{s}"] = dict(scores=sc, chosen=best, rows=rows)
        print(f"{d}: {len(cks)} kandidat, {time.time() - t0:.0f} s -> {os.path.basename(best)} "
              f"(lulus {sc[best]['pass_rate']*100:.1f} %, CTE {sc[best]['cte']:.2f} cm)")
    # konteks: kontroler acuan di set validasi yang sama
    refs = ["stanley:1.0", "stanley:4.0"] + [f"runs/car_v2abs_feas_s{s}/best.pt" for s in (1, 2, 3)]
    with Pool(procs or os.cpu_count()) as pool:
        rr = pool.map(_val_job, [(ck, i, variant_preset(prefix)) for ck in refs for i in range(n_val)], chunksize=4)
    rep["references"] = {ck: dict(pass_rate=float(np.mean([x["passed"] for x in rr if x["ck"] == ck])),
                                  cte=float(np.nanmean([x["cte"] for x in rr if x["ck"] == ck]))) for ck in refs}
    for ck, v in rep["references"].items():
        print(f"   acuan {ck:32s} lulus {v['pass_rate']*100:5.1f} %  CTE {v['cte']:.2f} cm")
    json.dump(rep, open(os.path.join(out, f"val_select_{prefix}.json"), "w"), indent=1)


def evalrl(out, prefix, procs=None, ckname="val_best.pt", extra=False):
    from multiprocessing import Pool
    jobs = [(("rl", f"runs/{prefix}_s{s}/{ckname}"), v, roi, d, sd) for (v, roi, d) in scenarios(extra)
            for s in (1, 2, 3) for sd in NOISE_SEEDS]
    t0 = time.time()
    with Pool(procs or os.cpu_count()) as pool:
        rows = pool.map(_job, jobs, chunksize=4)
    print(f"evalrl: {len(jobs)} episode, {time.time() - t0:.0f} s")
    res = {}
    for (v, roi, d) in scenarios(extra):
        per_seed = [summarize([r for r in rows if r["v"] == v and r["roi"] == roi and r["delay"] == d
                               and f"_s{s}/" in r["spec"][1].replace("\\", "/")]) for s in (1, 2, 3)]
        res[f"{v}|{roi}|{d}"] = {k: float(np.mean([p[k] for p in per_seed])) for k in per_seed[0] if not k.endswith("_std")} | \
                                 {k + "_std": float(np.std([p[k] for p in per_seed])) for k in per_seed[0] if not k.endswith("_std")}
    json.dump(dict(scenarios=res, rows=rows, ckpt=ckname), open(os.path.join(out, f"rl_eval_{prefix}{'_extra' if extra else ''}.json"), "w"), indent=1)
    return res


# ----------------------------------------------------------------------------- laporan
def report(out, prefix, extra=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sfx = "_extra" if extra else ""
    rois, delays = (ROIS_EXTRA, DELAYS_EXTRA) if extra else (ROIS, DELAYS)
    sw = json.load(open(os.path.join(out, f"stanley_sweep{sfx}.json")))["scenarios"]
    rlp = os.path.join(out, f"rl_eval_{prefix}{sfx}.json")
    rl = json.load(open(rlp))["scenarios"] if os.path.exists(rlp) else None
    lines = ["# Opsi B: skenario visibilitas (lintasan nyata 36 stiker, sim preset car, dengan noise)", "",
             "Stanley terbaik per skenario: k in {0.5..4} dengan % lulus (KAK + selesai) tertinggi, lalu RMS CTE terkecil "
             "(5 seed noise). PPO-L: mean ± std 3 seed training (tiap seed rata-rata 5 seed noise).", "",
             "| v | ROI | delay | k* | Stanley* CTE | lulus | lock | selesai | Stanley k=1 CTE | lulus | lock | selesai |"
             + (" PPO-L CTE | lulus | lock | selesai | Δ CTE (PPO-L − Stanley*) |" if rl else ""),
             "|---|---|---|---|---|---|---|---|---|---|---|---|" + ("---|---|---|---|---|" if rl else "")]
    flagged = []
    for (v, roi, d) in scenarios(extra):
        s = sw[f"{v}|{roi}|{d}"]
        b, k1 = s["best"], s["k1"]
        row = (f"| {v} | {roi} | {d} | {s['best_k']} | {b['cte_rms_cm']:.2f} | {b['pass']*100:.0f}% | {b['lock_%']:.1f} | "
               f"{b['selesai']*100:.0f}% | {k1['cte_rms_cm']:.2f} | {k1['pass']*100:.0f}% | {k1['lock_%']:.1f} | {k1['selesai']*100:.0f}% |")
        if rl:
            r = rl[f"{v}|{roi}|{d}"]
            row += (f" {r['cte_rms_cm']:.2f} ± {r['cte_rms_cm_std']:.2f} | {r['pass']*100:.0f}% | {r['lock_%']:.1f} | "
                    f"{r['selesai']*100:.0f}% | {r['cte_rms_cm'] - b['cte_rms_cm']:+.2f} |")
        lines.append(row)
        if b["lock_%"] < 95 or b["selesai"] < 1 or b["pass"] < 1:
            flagged.append((v, roi, d, s["best_k"], b))
    lines += ["", f"## Skenario di mana Stanley terbaik kehilangan garis (lock < 95 % / tidak selesai) atau gagal KAK: "
              f"{len(flagged)} dari {len(scenarios(extra))}", ""]
    for v, roi, d, k, b in flagged:
        lines.append(f"- v {v}, ROI {roi}, delay {d}: k* {k}, lulus {b['pass']*100:.0f} %, lock {b['lock_%']:.1f} %, "
                     f"selesai {b['selesai']*100:.0f} %, CTE {b['cte_rms_cm']:.2f} cm")
    if not flagged:
        lines.append(f"- **Tidak ada.** Di semua {len(scenarios(extra))} skenario ada k Stanley yang lulus KAK, selesai, dan lock >= 95 %.")
    if extra:
        lines[0] = lines[0] + " - PELENGKAP (ROI/delay di luar daftar yang diminta)"
    tag = f"_{prefix}" if rl else ""                     # tabel Stanley-saja lama tidak ditimpa
    open(os.path.join(out, f"scenarios{tag}{sfx}.md"), "w", encoding="utf-8").write("\n".join(lines))

    # heatmap: baris = ROI, kolom = (v, delay)
    cols = [(v, d) for v in SPEEDS for d in delays]
    panels = [("Stanley* RMS CTE [cm]", lambda v, r, d: sw[f"{v}|{r}|{d}"]["best"]["cte_rms_cm"]),
              ("Stanley* % lulus", lambda v, r, d: 100 * sw[f"{v}|{r}|{d}"]["best"]["pass"]),
              ("Stanley k=1 % lulus", lambda v, r, d: 100 * sw[f"{v}|{r}|{d}"]["k1"]["pass"]),
              ("k* Stanley", lambda v, r, d: sw[f"{v}|{r}|{d}"]["best_k"])]
    if rl:
        panels += [("PPO-L % lulus", lambda v, r, d: 100 * rl[f"{v}|{r}|{d}"]["pass"]),
                   ("Δ CTE PPO-L − Stanley* [cm]", lambda v, r, d: rl[f"{v}|{r}|{d}"]["cte_rms_cm"] - sw[f"{v}|{r}|{d}"]["best"]["cte_rms_cm"])]
    fig, axs = plt.subplots(len(panels) // 2 + len(panels) % 2, 2, figsize=(16, 3.3 * ((len(panels) + 1) // 2)))
    for ax, (title, f) in zip(axs.ravel(), panels):
        M = np.array([[f(v, r, d) for (v, d) in cols] for r in rois])
        cmap = "RdBu_r" if "Δ" in title else ("RdYlGn" if "lulus" in title else "viridis")
        kw = dict(vmin=-max(abs(M).max(), 0.1), vmax=max(abs(M).max(), 0.1)) if "Δ" in title else \
             (dict(vmin=0, vmax=100) if "lulus" in title else {})
        im = ax.imshow(M, cmap=cmap, aspect="auto", **kw)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:.1f}" if abs(M[i, j]) < 100 else f"{M[i, j]:.0f}", ha="center", va="center", fontsize=7)
        ax.set_xticks(range(len(cols)), [f"v{v}\nd{d}" for v, d in cols], fontsize=7)
        ax.set_yticks(range(len(rois)), list(rois), fontsize=8)
        ax.set_title(title, fontsize=10)
        plt.colorbar(im, ax=ax, fraction=0.03)
    for ax in axs.ravel()[len(panels):]:
        ax.axis("off")
    fig.suptitle("Opsi B: skenario (baris ROI, kolom v_real / delay buatan)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"scenarios_heatmap{tag}{sfx}.png"), dpi=120)
    print("->", os.path.join(out, f"scenarios{tag}{sfx}.md"), f"+ scenarios_heatmap{tag}{sfx}.png;", len(flagged), "skenario ditandai")
    return flagged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["sweep", "costs", "select", "evalrl", "report"])
    ap.add_argument("--runs", default="car_B")
    ap.add_argument("--extra", action="store_true", help="skenario pelengkap (ROIS_EXTRA x DELAYS_EXTRA)")
    ap.add_argument("--procs", type=int, default=None)
    ap.add_argument("--ckname", default="val_best.pt", help="checkpoint per run untuk evalrl")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.what == "sweep":
        sweep(a.out, a.procs, a.extra)
        report(a.out, a.runs, a.extra)
    elif a.what == "costs":
        costs(a.out, a.procs, preset=variant_preset(a.runs))
    elif a.what == "select":
        select(a.out, a.runs, a.procs)
    elif a.what == "evalrl":
        evalrl(a.out, a.runs, a.procs, ckname=a.ckname, extra=a.extra)
        report(a.out, a.runs, a.extra)
    else:
        report(a.out, a.runs, a.extra)


if __name__ == "__main__":
    main()

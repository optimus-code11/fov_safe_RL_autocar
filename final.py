"""Tugas akhir: PPO-L vs Stanley sesuai KAK (k = 0.8 / 1.0 / 1.2) di lintasan nyata, setup penuh (tanpa ROI),
v_real 0.11 m/s, dengan noise. Hasil -> results/car/final/, run -> runs/car_final_*.

  python final.py stanley                 # Stanley KAK (+ k lain untuk pembahasan) di lintasan nyata
  python final.py costs                   # J_C / J_E kontroler acuan di distribusi training car_final -> batas feasible
  python final.py select --runs car_final_c1   # pilih checkpoint di path acak validasi (BUKAN lintasan nyata)
  python final.py evalrl --runs car_final_c1   # val_best.pt 3 seed di lintasan nyata
  python final.py report                  # tabel akhir + plot deret waktu

Metrik (analyze_run.metrics di log simulasi): RMS CTE, CTE maks, RMS HE, max |alpha|, lock %, osilasi setir > 1 Hz,
delta maks, % lulus (KAK + selesai). Lintasan nyata TIDAK dipakai untuk training maupun pemilihan checkpoint.
"""
import argparse
import glob
import json
import os
import shutil
import time

import numpy as np

OUT = "results/car/final"
V_REAL = 0.11
KAK_KS = (0.8, 1.0, 1.2)
OTHER_KS = (0.5, 0.75, 1.5, 2.0, 2.5, 3.0, 4.0)       # pembahasan saja (di luar KAK)
NOISE_SEEDS = tuple(range(10))                      # seed noise di lintasan nyata
METRICS = ("cte_rms_cm", "cte_maks_cm", "he_rms_deg", "max_alpha_deg", "lock_%", "osc_amp_deg_>1Hz",
           "steer_maks_deg", "pass")
LABELS = {"cte_rms_cm": "RMS CTE [cm]", "cte_maks_cm": "CTE maks [cm]", "he_rms_deg": "RMS HE [deg]",
          "max_alpha_deg": "max \\|alpha\\| [deg]", "lock_%": "lock [%]", "osc_amp_deg_>1Hz": "osc >1 Hz [deg]",
          "steer_maks_deg": "delta maks [deg]", "pass": "lulus KAK [%]"}
PRESET = "car_final"
OSC_MAX = 1.0


def _pool(procs):
    from multiprocessing import Pool
    return Pool(procs or os.cpu_count())


# ----------------------------------------------------------------------------- lintasan nyata
def real_episode(spec, seed, noise=True):
    from optionB import run_episode_real
    return run_episode_real(spec, V_REAL, "penuh", 0, seed, noise=noise)


def _real_job(args):
    spec, seed = args
    from evaluate_car import kak
    m = kak(real_episode(spec, seed))
    m["pass"] = bool(m["kak_lulus"] and m["selesai"])
    return dict(spec=list(spec), seed=seed, **m)


def agg(rows):
    return {k: float(np.nanmean([float(r[k]) for r in rows])) for k in METRICS} | \
           {k + "_std": float(np.nanstd([float(r[k]) for r in rows])) for k in METRICS} | \
           {"osc_max": float(np.max([r["osc_amp_deg_>1Hz"] for r in rows])), "n": len(rows)}


def stanley(out, procs=None):
    ks = KAK_KS + OTHER_KS
    jobs = [(("stanley", k), s) for k in ks for s in NOISE_SEEDS]
    t0 = time.time()
    with _pool(procs) as p:
        rows = p.map(_real_job, jobs, chunksize=2)
    res = {str(k): agg([r for r in rows if r["spec"][1] == k]) for k in ks}
    json.dump(dict(per_k=res, rows=rows, v=V_REAL, noise_seeds=NOISE_SEEDS), open(f"{out}/stanley_real.json", "w"), indent=1)
    print(f"stanley: {len(jobs)} episode, {time.time() - t0:.0f} s")
    for k in ks:
        r = res[str(k)]
        print(f"  k={k:4}: " + "  ".join(f"{m[:8]} {r[m]:6.2f}" for m in METRICS))


def evalrl(out, prefix, procs=None, ckname="val_best.pt"):
    cks = [f"runs/{prefix}_s{s}/{ckname}" for s in (1, 2, 3)]
    jobs = [(("rl", ck), s) for ck in cks for s in NOISE_SEEDS]
    with _pool(procs) as p:
        rows = p.map(_real_job, jobs, chunksize=2)
    per_seed = {ck: agg([r for r in rows if r["spec"][1] == ck]) for ck in cks}
    mean = {k: float(np.mean([per_seed[c][k] for c in cks])) for k in METRICS} | \
           {k + "_std": float(np.std([per_seed[c][k] for c in cks])) for k in METRICS} | \
           {"osc_max": float(max(per_seed[c]["osc_max"] for c in cks)),
            "pass_min_seed": float(min(per_seed[c]["pass"] for c in cks))}
    tag = prefix if ckname == "val_best.pt" else f"{prefix}@{ckname.replace('.pt', '')}"
    json.dump(dict(per_seed=per_seed, mean=mean, rows=rows, ckname=ckname), open(f"{out}/rl_real_{tag}.json", "w"), indent=1)
    print(f"{tag}: " + "  ".join(f"{m[:8]} {mean[m]:6.2f}±{mean[m + '_std']:.2f}" for m in METRICS))
    for ck in cks:
        r = per_seed[ck]
        print(f"   {ck}: lulus {r['pass']*100:.0f} %  osc maks {r['osc_max']:.2f}  CTE {r['cte_rms_cm']:.2f}  HE {r['he_rms_deg']:.2f}")
    return mean


# ----------------------------------------------------------------------------- batas cost (distribusi training)
def costs(out, procs=None, n_ep=200, margin=0.15):
    from optionB import _cost_job
    specs = [("stanley", k) for k in KAK_KS] + [("rl", f"runs/car_v2abs_feas_s{s}/{c}") for s in (1, 2, 3)
                                                 for c in ("best.pt", "last.pt")]
    jobs = [(sp, i, PRESET) for sp in specs for i in range(n_ep)]
    t0 = time.time()
    with _pool(procs) as p:
        rows = p.map(_cost_job, jobs, chunksize=4)
    print(f"cost: {len(jobs)} episode, {time.time() - t0:.0f} s")
    summ = {}
    for sp in specs:
        rs = [r for r in rows if r["spec"] == list(sp)]
        summ[f"{sp[0]}:{sp[1]}"] = dict(Jc=float(np.mean([r["Jc"] for r in rs])), Je=float(np.mean([r["Je"] for r in rs])),
                                        reached=float(np.mean([r["reached"] for r in rs])),
                                        steps=float(np.mean([r["steps"] for r in rs])))
    # acuan = tingkat selesai tertinggi; seri -> J_C + J_E/10 terkecil (cara yang sama dengan results/car/feasible)
    ref = max(summ, key=lambda k: (round(summ[k]["reached"], 3), -(summ[k]["Jc"] + summ[k]["Je"] / 10)))
    d_c, d_e = round(summ[ref]["Jc"] * (1 + margin), 1), round(summ[ref]["Je"] * (1 + margin), 1)
    json.dump(dict(summary=summ, ref=ref, cost_limit=d_c, cost_limit_e=d_e, margin=margin, preset=PRESET, rows=rows),
              open(f"{out}/costs_{PRESET}.json", "w"), indent=1)
    for k, s in summ.items():
        print(f"{k:36s} J_C {s['Jc']:6.1f}  J_E {s['Je']:7.1f}  selesai {s['reached']:.2f}  langkah {s['steps']:.0f}")
    print(f"acuan {ref} -> d = {d_c}, d_e = {d_e}")


# ----------------------------------------------------------------------------- pemilihan checkpoint
def _val_job(args):
    ck, seed = args
    from car_env import CarEnv, PiStanley, run_car_episode
    from config import PRESETS
    from controllers import RLPolicy
    from evaluate_car import kak
    env = CarEnv(PRESETS[PRESET]())                 # DR penuh car_final, seed validasi terpisah dari training
    ctl = PiStanley(k=float(ck.split(":")[1])) if ck.startswith("stanley:") else RLPolicy(ck)
    m = kak(run_car_episode(env, ctl, seed=95_000 + seed))
    return dict(ck=ck, seed=seed, passed=bool(m["kak_lulus"] and m["selesai"]), osc=m["osc_amp_deg_>1Hz"],
                cte=m["cte_rms_cm"], he=m["he_rms_deg"])


def val_score(rows):
    return dict(pass_rate=float(np.mean([x["passed"] for x in rows])),
                osc_ok=float(np.mean([x["osc"] < OSC_MAX for x in rows])),
                osc=float(np.nanmean([x["osc"] for x in rows])),
                cte=float(np.nanmean([x["cte"] for x in rows])), he=float(np.nanmean([x["he"] for x in rows])))


def score_key(s):
    """lulus KAK, lalu osilasi < 1 deg, lalu RMS CTE + RMS HE (lebih kecil lebih baik)."""
    return (round(s["pass_rate"], 6), round(s["osc_ok"], 6), -(s["cte"] + s["he"]))


def select(out, prefix, procs=None, n_val=40):
    rep = {}
    for s in (1, 2, 3):
        d = f"runs/{prefix}_s{s}"
        cks = sorted(glob.glob(f"{d}/ckpt_*.pt")) + [f"{d}/best.pt", f"{d}/last.pt"]
        t0 = time.time()
        with _pool(procs) as p:
            rows = p.map(_val_job, [(ck, i) for ck in cks for i in range(n_val)], chunksize=2)
        sc = {ck: val_score([x for x in rows if x["ck"] == ck]) for ck in cks}
        best = max(cks, key=lambda c: score_key(sc[c]))
        shutil.copyfile(best, f"{d}/val_best.pt")
        rep[f"s{s}"] = dict(scores=sc, chosen=best, rows=rows)
        b = sc[best]
        print(f"{d}: {len(cks)} kandidat, {time.time() - t0:.0f} s -> {os.path.basename(best)} (lulus {b['pass_rate']*100:.0f} %, "
              f"osc<1 {b['osc_ok']*100:.0f} %, osc {b['osc']:.2f}, CTE {b['cte']:.2f}, HE {b['he']:.2f})", flush=True)
    json.dump(rep, open(f"{out}/val_select_{prefix}.json", "w"), indent=1)


def select_refs(out, procs=None, n_val=40):
    refs = [f"stanley:{k}" for k in KAK_KS] + [f"runs/car_v2abs_feas_s{s}/{c}" for s in (1, 2, 3) for c in ("best.pt", "last.pt")]
    with _pool(procs) as p:
        rows = p.map(_val_job, [(ck, i) for ck in refs for i in range(n_val)], chunksize=2)
    res = {ck: val_score([x for x in rows if x["ck"] == ck]) for ck in refs}
    json.dump(dict(scores=res, rows=rows), open(f"{out}/val_refs.json", "w"), indent=1)
    for ck, v in res.items():
        print(f"  {ck:36s} lulus {v['pass_rate']*100:5.1f} %  osc<1 {v['osc_ok']*100:5.1f} %  osc {v['osc']:.2f}  "
              f"CTE {v['cte']:.2f}  HE {v['he']:.2f}")


# ----------------------------------------------------------------------------- laporan
def _fmt(r, m, std=True):
    x = r[m] * (100 if m == "pass" else 1)
    if not std:
        return f"{x:.2f}" if m != "pass" else f"{x:.0f}"
    s = r[m + "_std"] * (100 if m == "pass" else 1)
    return f"{x:.2f} ± {s:.2f}" if m != "pass" else f"{x:.0f} ± {s:.0f}"


def report(out, best_prefix, variants):
    sr = json.load(open(f"{out}/stanley_real.json"))["per_k"]
    lines = ["# Tugas akhir: PPO-L vs Stanley KAK, lintasan nyata, tanpa ROI, v_real 0.11 m/s, dengan noise", "",
             f"Stanley: mean ± std atas {len(NOISE_SEEDS)} seed noise. PPO-L: mean ± std atas 3 seed training "
             f"(tiap seed = rata-rata {len(NOISE_SEEDS)} seed noise; checkpoint `val_best.pt` dipilih di path acak validasi).",
             "", "| Kontroler | " + " | ".join(LABELS[m] for m in METRICS) + " | osc maks [deg] |",
             "|---|" + "---|" * (len(METRICS) + 1)]
    for k in KAK_KS:
        r = sr[str(k)]
        lines.append(f"| Stanley k = {k} (KAK) | " + " | ".join(_fmt(r, m) for m in METRICS) + f" | {r['osc_max']:.2f} |")
    rows = {}
    for v in variants:
        p = f"{out}/rl_real_{v}.json"
        if os.path.exists(p):
            rows[v] = json.load(open(p))
    for v, d in rows.items():
        r = d["mean"]
        name = f"**PPO-L {v}**" if v == best_prefix else f"PPO-L {v}"
        lines.append(f"| {name} | " + " | ".join(_fmt(r, m) for m in METRICS) + f" | {r['osc_max']:.2f} |")
    kbest = min(OTHER_KS + KAK_KS, key=lambda k: (-sr[str(k)]["pass"], sr[str(k)]["cte_rms_cm"]))
    r = sr[str(kbest)]
    lines += ["", f"Pembahasan (bukan pembanding utama): Stanley k terbaik di luar KAK (lulus 100 %, RMS CTE terkecil) = "
              f"**k = {kbest}**: " + ", ".join(f"{LABELS[m]} {_fmt(r, m, False)}" for m in METRICS) + "."]
    if best_prefix in rows:
        b = rows[best_prefix]["mean"]
        lines += ["", f"## Target vs hasil ({best_prefix})", "", "| Target | Hasil | Tercapai |", "|---|---|---|"]
        kak = [sr[str(k)] for k in KAK_KS]

        def row(name, val, ok):
            lines.append(f"| {name} | {val} | {'ya' if ok else '**tidak**'} |")
        row("RMS CTE < ketiga Stanley KAK", f"{b['cte_rms_cm']:.2f} vs min {min(x['cte_rms_cm'] for x in kak):.2f} cm",
            b["cte_rms_cm"] < min(x["cte_rms_cm"] for x in kak))
        row("RMS HE < ketiga Stanley KAK", f"{b['he_rms_deg']:.2f} vs min {min(x['he_rms_deg'] for x in kak):.2f} deg",
            b["he_rms_deg"] < min(x["he_rms_deg"] for x in kak))
        row("lock % >= Stanley KAK (min 0.2 % toleransi)", f"{b['lock_%']:.2f} vs maks {max(x['lock_%'] for x in kak):.2f} %",
            b["lock_%"] >= max(x["lock_%"] for x in kak) - 0.2)
        row("max \\|alpha\\| <= Stanley KAK", f"{b['max_alpha_deg']:.2f} vs {', '.join(f'{x['max_alpha_deg']:.2f}' for x in kak)} deg",
            b["max_alpha_deg"] <= max(x["max_alpha_deg"] for x in kak))
        row("osilasi < 1.0 deg (semua episode)", f"maks {b['osc_max']:.2f} deg", b["osc_max"] < OSC_MAX)
        row("lulus KAK 100 % semua seed", f"seed terburuk {b['pass_min_seed']*100:.0f} %", b["pass_min_seed"] >= 1.0)
    open(f"{out}/final_table.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def plot_ts(out, rl_ckpt, seed=0):
    """Deret waktu CTE, HE, alpha, delta: Stanley k = 1 vs PPO-L (satu seed noise yang sama)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from evaluate_car import to_pi_log
    fig, ax = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
    for spec, lab, col in ((("stanley", 1.0), "Stanley k = 1.0", "tab:blue"), (("rl", rl_ckpt), "PPO-L", "tab:red")):
        lg = real_episode(spec, seed)
        d = to_pi_log(lg)
        t = np.asarray(d["t"]) - d["t"][0]
        ax[0].plot(t, 100 * np.asarray(d["cte_m"]), color=col, label=lab)
        ax[1].plot(t, np.degrees(d["he_rad"]), color=col)
        ax[2].plot(t[:len(lg["alpha"])], np.degrees(lg["alpha"])[:len(t)], color=col)
        ax[3].plot(t, np.degrees(d["delta_sent_rad"]), color=col)
    for a, yl in zip(ax, ("CTE detektor [cm]", "HE detektor [deg]", "alpha [deg]", "delta terkirim [deg]")):
        a.set_ylabel(yl)
        a.grid(alpha=0.3)
        a.axhline(0, color="k", lw=0.5)
    ax[0].axhspan(-5, 5, color="green", alpha=0.07)
    ax[0].legend()
    ax[3].set_xlabel("waktu [s]")
    fig.suptitle(f"Lintasan nyata, v 0.11 m/s, tanpa ROI, dengan noise (seed {seed})")
    fig.tight_layout()
    fig.savefig(f"{out}/timeseries_k1_vs_ppol.png", dpi=120)
    print("->", f"{out}/timeseries_k1_vs_ppol.png")


def pareto(out, procs=None, seeds=(0, 1, 2, 3, 4)):
    """DIAGNOSTIK (bukan pemilihan): semua checkpoint semua run car_final_* + Stanley k di lintasan nyata.
    Menjawab: adakah kontroler yang mencapai CTE < Stanley k=1.2 DAN HE < Stanley k=0.8 sekaligus?"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cks = sorted(glob.glob("runs/car_final_c*_s*/ckpt_*.pt")) + sorted(glob.glob("runs/car_final_c*_s*/last.pt")) + \
        [f"runs/car_v2abs_feas_s{s}/{c}" for s in (1, 2, 3) for c in ("best.pt", "last.pt")]
    specs = [("rl", c) for c in cks] + [("stanley", k) for k in (0.3, 0.4, 0.5, 0.6, 0.7) + KAK_KS + OTHER_KS]
    t0 = time.time()
    with _pool(procs) as p:
        rows = p.map(_real_job, [(sp, s) for sp in specs for s in seeds], chunksize=2)
    res = {f"{sp[0]}:{sp[1]}": agg([r for r in rows if r["spec"] == list(sp)]) for sp in specs}
    json.dump(dict(points=res, seeds=seeds), open(f"{out}/pareto_diagnostic.json", "w"), indent=1)
    print(f"pareto: {len(rows)} episode, {time.time() - t0:.0f} s")
    _plot_pareto(out, res)


def _plot_pareto(out, res, overlay=None, png=None, title=None):
    """overlay: list dict(label, color, marker, seeds=[(cte, he)], mean=(cte, he)) -> titik pemilihan ulang (reselect).
    out = folder sumber stanley_real.json; png = file keluaran (default <out>/pareto_cte_he.png)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sr = json.load(open(f"{out}/stanley_real.json"))["per_k"]
    c_t, h_t = sr["1.2"]["cte_rms_cm"], sr["0.8"]["he_rms_deg"]
    fig, ax = plt.subplots(figsize=(8, 6))
    rl = {k: v for k, v in res.items() if k.startswith("rl:")}
    ok = [k for k, v in rl.items() if v["pass"] >= 1 and v["osc_max"] < OSC_MAX]
    ax.scatter([rl[k]["cte_rms_cm"] for k in rl], [rl[k]["he_rms_deg"] for k in rl], s=10, c="lightgray",
               label="checkpoint PPO-L (semua)")
    ax.scatter([rl[k]["cte_rms_cm"] for k in ok], [rl[k]["he_rms_deg"] for k in ok], s=14, c="tab:red",
               label="PPO-L lulus 100 % & osc < 1 deg")
    st = sorted((float(k.split(":")[1]), v) for k, v in res.items() if k.startswith("stanley:"))
    ax.plot([v["cte_rms_cm"] for _, v in st], [v["he_rms_deg"] for _, v in st], "o-", c="tab:blue", label="Stanley k")
    for k, v in st:
        ax.annotate(f"{k:g}", (v["cte_rms_cm"], v["he_rms_deg"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.axvline(c_t, ls="--", c="k", lw=0.8)
    ax.axhline(h_t, ls="--", c="k", lw=0.8)
    ax.fill_between([0, c_t], 0, h_t, color="green", alpha=0.08, label="target (CTE < k1.2, HE < k0.8)")
    if overlay:
        c1, h1 = sr["1.0"]["cte_rms_cm"], sr["1.0"]["he_rms_deg"]
        ax.plot([0, c1, c1], [h1, h1, 0], ls=":", c="tab:purple", lw=1.2, label="mendominasi Stanley k = 1.0")
        for o in overlay:
            ax.scatter(*zip(*o["seeds"]), s=28, marker=o["marker"], facecolors="none", edgecolors=o["color"], lw=1.2)
            ax.scatter(*o["mean"], s=110, marker=o["marker"], c=o["color"], edgecolors="k", zorder=5, label=o["label"])
    ax.set_xlim(1.5, 6.5)
    ax.set_ylim(9, 16.5)
    ax.set_xlabel("RMS CTE [cm]")
    ax.set_ylabel("RMS HE [deg]")
    ax.set_title(title or ("Lintasan nyata 0.11 m/s (diagnostik, 5 seed noise)" +
                 ("\n+ pemilihan ulang berbobot HE (10 seed noise; isi = mean 3 seed, kosong = per seed)" if overlay else "")),
                 fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(png or f"{out}/pareto_cte_he.png", dpi=120)
    if overlay:
        return
    hit = [k for k in ok if rl[k]["cte_rms_cm"] < c_t and rl[k]["he_rms_deg"] < h_t]
    print(f"checkpoint lulus & osc<1: {len(ok)} dari {len(rl)}; di daerah target: {len(hit)}")
    for k in sorted(ok, key=lambda k: rl[k]["he_rms_deg"])[:10]:
        v = rl[k]
        print(f"  {k:48s} CTE {v['cte_rms_cm']:.2f}  HE {v['he_rms_deg']:.2f}  osc maks {v['osc_max']:.2f}  alpha {v['max_alpha_deg']:.1f}")
    for k, v in st:
        print(f"  stanley {k:4}: CTE {v['cte_rms_cm']:.2f}  HE {v['he_rms_deg']:.2f}  lulus {v['pass']*100:.0f} %")


E_REF_CM, PSI_REF_DEG = 3.0, 10.0
HE_WEIGHTS = (1, 2, 3)
VARIANTS = tuple(f"car_final_c{i}" for i in range(1, 7))


def he_score(s, w):
    """Skor validasi berbobot HE (lebih kecil lebih baik): RMS_CTE/e_ref + w * RMS_HE/psi_ref."""
    return s["cte"] / E_REF_CM + w * s["he"] / PSI_REF_DEG


def reselect(out, procs=None):
    """Pilih ulang checkpoint dari run yang ada dengan skor validasi berbobot HE (data validasi tersimpan di
    val_select_*.json, path acak seed 95000+, BUKAN lintasan nyata): syarat lulus KAK (pass rate tertinggi), lalu
    he_score terkecil. Lalu evaluasi pilihan di lintasan nyata (0.11 m/s, 10 seed noise)."""
    picks, vstats = {}, {}
    for v in VARIANTS:
        d = json.load(open(f"{out}/val_select_{v}.json"))
        for s in (1, 2, 3):
            rows = d[f"s{s}"]["rows"]
            cks = sorted({r["ck"] for r in rows})
            sc = {ck: val_score([r for r in rows if r["ck"] == ck]) for ck in cks}
            for w in HE_WEIGHTS:
                best = max(cks, key=lambda c: (round(sc[c]["pass_rate"], 6), -he_score(sc[c], w)))
                picks.setdefault(str(w), {}).setdefault(v, []).append(best.replace("\\", "/"))
                vstats.setdefault(str(w), {}).setdefault(v, []).append(dict(sc[best], score=he_score(sc[best], w)))
    uniq = sorted({ck for pw in picks.values() for pv in pw.values() for ck in pv})
    t0 = time.time()
    with _pool(procs) as p:
        rows = p.map(_real_job, [(("rl", ck), s) for ck in uniq for s in NOISE_SEEDS], chunksize=2)
    per_ck = {ck: agg([r for r in rows if r["spec"][1] == ck]) for ck in uniq}
    print(f"reselect: {len(uniq)} checkpoint unik, {len(rows)} episode, {time.time() - t0:.0f} s")
    k1 = json.load(open(f"{out}/stanley_real.json"))["per_k"]["1.0"]
    res = {}
    for w in map(str, HE_WEIGHTS):
        res[w] = {}
        for v in VARIANTS:
            ps = [per_ck[c] for c in picks[w][v]]
            m = {k: float(np.mean([x[k] for x in ps])) for k in METRICS} | \
                {k + "_std": float(np.std([x[k] for x in ps])) for k in METRICS} | \
                {"osc_max": float(max(x["osc_max"] for x in ps)), "pass_min_seed": float(min(x["pass"] for x in ps))}
            vm = {k: float(np.mean([x[k] for x in vstats[w][v]])) for k in ("pass_rate", "score", "cte", "he", "osc_ok")}
            dom = bool(m["cte_rms_cm"] < k1["cte_rms_cm"] and m["he_rms_deg"] < k1["he_rms_deg"]
                       and m["lock_%"] >= k1["lock_%"] and m["pass_min_seed"] >= 1.0)
            res[w][v] = dict(ckpts=picks[w][v], real=m, per_seed=[per_ck[c] for c in picks[w][v]], val=vm, dominates_k1=dom,
                             val_per_seed=vstats[w][v])
        res[w]["_val_best"] = max(VARIANTS, key=lambda v: (round(res[w][v]["val"]["pass_rate"], 6), -res[w][v]["val"]["score"]))
    json.dump(dict(results=res, k1=k1, e_ref_cm=E_REF_CM, psi_ref_deg=PSI_REF_DEG, noise_seeds=NOISE_SEEDS),
              open(f"{out}/reselect_he.json", "w"), indent=1)

    L = ["# Pemilihan ulang checkpoint berbobot HE (tanpa training ulang)", "",
         f"Skor validasi = RMS_CTE/{E_REF_CM:g} cm + w * RMS_HE/{PSI_REF_DEG:g} deg (lebih kecil lebih baik), syarat lulus KAK "
         "(pass rate validasi tertinggi per seed). Data validasi = path acak car_final (seed 95000+, 40 episode per checkpoint), "
         "BUKAN lintasan nyata. Lalu evaluasi di lintasan nyata 0.11 m/s, 10 seed noise; mean ± std 3 seed training.", "",
         f"Mendominasi Stanley k = 1.0: RMS CTE < {k1['cte_rms_cm']:.2f} cm DAN RMS HE < {k1['he_rms_deg']:.2f} deg DAN "
         f"lock >= {k1['lock_%']:.2f} % DAN lulus KAK 100 % semua seed. **Tebal** = varian terbaik menurut skor validasi untuk w itu.", "",
         "| w | varian | val: lulus / skor / HE | RMS CTE [cm] | RMS HE [deg] | max \\|alpha\\| [deg] | lock [%] | osc mean (maks) [deg] "
         "| lulus KAK (seed terburuk) | mendominasi k=1.0 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for w in map(str, HE_WEIGHTS):
        for v in VARIANTS:
            r, m, vm = res[w][v], res[w][v]["real"], res[w][v]["val"]
            name = f"**{v}**" if v == res[w]["_val_best"] else v
            L.append(f"| {w} | {name} | {vm['pass_rate']*100:.0f} % / {vm['score']:.2f} / {vm['he']:.2f} | "
                     f"{m['cte_rms_cm']:.2f} ± {m['cte_rms_cm_std']:.2f} | {m['he_rms_deg']:.2f} ± {m['he_rms_deg_std']:.2f} | "
                     f"{m['max_alpha_deg']:.1f} | {m['lock_%']:.2f} | {m['osc_amp_deg_>1Hz']:.2f} ({m['osc_max']:.2f}) | "
                     f"{m['pass']*100:.0f} % ({m['pass_min_seed']*100:.0f} %) | {'**ya**' if r['dominates_k1'] else 'tidak'} |")
    L += ["", f"Stanley k = 1.0: RMS CTE {k1['cte_rms_cm']:.2f}, RMS HE {k1['he_rms_deg']:.2f}, max |alpha| {k1['max_alpha_deg']:.1f}, "
          f"lock {k1['lock_%']:.2f} %, osc {k1['osc_amp_deg_>1Hz']:.2f} ({k1['osc_max']:.2f}), lulus 100 %.", "", "Checkpoint terpilih:", ""]
    for w in map(str, HE_WEIGHTS):
        v = res[w]["_val_best"]
        L.append(f"- w = {w} ({v}): " + ", ".join(f"`{c}` (CTE {x['cte_rms_cm']:.2f} / HE {x['he_rms_deg']:.2f} / osc maks {x['osc_max']:.2f})"
                                               for c, x in zip(res[w][v]["ckpts"], res[w][v]["per_seed"])))
    open(f"{out}/reselect_he.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))

    cols = {"1": ("tab:orange", "s"), "2": ("tab:green", "D"), "3": ("tab:purple", "^")}
    overlay = []
    for w in map(str, HE_WEIGHTS):
        v = res[w]["_val_best"]
        m = res[w][v]
        overlay.append(dict(label=f"pilih ulang w={w} ({v.replace('car_final_', '')}){' - dominasi k=1' if m['dominates_k1'] else ''}",
                            color=cols[w][0], marker=cols[w][1],
                            seeds=[(x["cte_rms_cm"], x["he_rms_deg"]) for x in m["per_seed"]],
                            mean=(m["real"]["cte_rms_cm"], m["real"]["he_rms_deg"])))
    _plot_pareto(out, json.load(open(f"{out}/pareto_diagnostic.json"))["points"], overlay)
    print("->", f"{out}/reselect_he.md, reselect_he.json, pareto_cte_he.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["stanley", "costs", "select", "select_refs", "evalrl", "report", "plot", "pareto", "reselect"])
    ap.add_argument("--runs", default="car_final_c1")
    ap.add_argument("--variants", default="", help="report: daftar varian dipisah koma")
    ap.add_argument("--ckname", default="val_best.pt")
    ap.add_argument("--ckpt", default=None, help="plot: checkpoint PPO-L")
    ap.add_argument("--procs", type=int, default=None)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.what == "stanley":
        stanley(a.out, a.procs)
    elif a.what == "costs":
        costs(a.out, a.procs)
    elif a.what == "select":
        select(a.out, a.runs, a.procs)
    elif a.what == "select_refs":
        select_refs(a.out, a.procs)
    elif a.what == "evalrl":
        evalrl(a.out, a.runs, a.procs, a.ckname)
    elif a.what == "report":
        report(a.out, a.runs, [v for v in a.variants.split(",") if v])
    elif a.what == "pareto":
        pareto(a.out, a.procs)
    elif a.what == "reselect":
        reselect(a.out, a.procs)
    else:
        plot_ts(a.out, a.ckpt)


if __name__ == "__main__":
    main()

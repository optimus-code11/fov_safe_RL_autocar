"""Opt2: kestabilan varian car_opt_a dengan CAPS (Mysore dkk. 2021) atau filter orde-1 perintah setir.
Run -> runs/car_opt2_<varian>_s<seed>, hasil -> results/car/opt2/ (results/car/opt tidak ditimpa).

  bash results/car/opt2/train.sh "t05s05 t05s2 t2s05 t2s2 f03 f05" "1 2"     # screening, 2 seed
  python final_opt2.py select --runs car_opt2_f03        # SEMUA seed yang ada; aturan SAMA dengan final_opt.select
  python final_opt2.py screen                            # varian terbaik menurut VALIDASI
  bash results/car/opt2/train.sh "<terbaik>" "3 4 5"      # total 5 seed
  python final_opt2.py evalreal --runs car_opt2_f03      # lintasan nyata, 10 seed noise, semua seed
  python final_opt2.py testset --runs car_opt2_f03,...   # set uji 40 path
  python final_opt2.py report

Aturan pemilihan checkpoint = final_opt: set validasi car_opt (60 path, seed 98000+), berpasangan dengan Stanley k = 1
(val_ref_stanley_k1.json dari results/car/opt), syarat lulus >= Stanley & osc maks <= 2 deg, lalu % path CTE DAN HE < Stanley,
lalu RMS CTE. Lintasan nyata dan set uji 40 path TIDAK dipakai untuk training maupun pemilihan.
"""
import argparse
import glob
import json
import os
import re
import shutil
import time

import numpy as np

import final as F
import final_opt as O

OUT = "results/car/opt2"
VARIANTS = ("t05s05", "t05s2", "t2s05", "t2s2", "f03", "f05")
DESC = {"t05s05": "CAPS λ_T 0.5, λ_S 0.5", "t05s2": "CAPS λ_T 0.5, λ_S 2", "t2s05": "CAPS λ_T 2, λ_S 0.5",
        "t2s2": "CAPS λ_T 2, λ_S 2", "f03": "filter β 0.3", "f05": "filter β 0.5"}
OSC_REAL = 2.0


def seeds_of(prefix):
    ds = glob.glob(f"runs/{prefix}_s*")
    return sorted(int(re.search(r"_s(\d+)$", d).group(1)) for d in ds if re.search(r"_s(\d+)$", d)
                  and os.path.exists(f"{d}/history.json"))


def select(prefix, procs=None):
    ref = O._ref_rows()
    p = f"{OUT}/val_select_{prefix}.json"
    rep = json.load(open(p)) if os.path.exists(p) else {}
    rep.update(stanley_k1=O._val_score(list(ref.values())), rule="gate(lulus>=Stanley & osc_max<=2) -> %both -> -CTE")
    for s in seeds_of(prefix):
        if f"s{s}" in rep:
            continue
        d = f"runs/{prefix}_s{s}"
        cks = [c.replace("\\", "/") for c in sorted(glob.glob(f"{d}/ckpt_*.pt"))] + [f"{d}/best.pt", f"{d}/last.pt"]
        t0 = time.time()
        with F._pool(procs) as pool:
            rows = pool.map(O._val_job, [(ck, i) for ck in cks for i in range(O.N_VAL)], chunksize=2)
        sc = {ck: O._val_score([x for x in rows if x["ck"] == ck], ref) for ck in cks}
        best = max(cks, key=lambda c: O.sel_key(sc[c]))
        shutil.copyfile(best, f"{d}/val_best.pt")
        rep[f"s{s}"] = dict(scores=sc, chosen=best, rows=rows)
        b = sc[best]
        print(f"{d}: {len(cks)} kandidat, {time.time() - t0:.0f} s -> {os.path.basename(best)} (syarat {b['gate']}, "
              f"both {b['both']*100:.0f} %, lulus {b['pass_rate']*100:.0f} %, osc maks {b['osc_max']:.2f}, CTE {b['cte']:.2f}, "
              f"HE {b['he']:.2f})", flush=True)
        json.dump(rep, open(p, "w"), indent=1)


def val_summary(prefix):
    d = json.load(open(f"{OUT}/val_select_{prefix}.json"))
    sc = [d[k]["scores"][d[k]["chosen"]] for k in sorted(d) if re.fullmatch(r"s\d+", k)]
    return dict(n=len(sc), n_gate=sum(x["gate"] for x in sc), both=float(np.mean([x["both"] for x in sc])),
                cte=float(np.mean([x["cte"] for x in sc])), he=float(np.mean([x["he"] for x in sc])),
                osc_max=float(max(x["osc_max"] for x in sc)), per_seed=sc)


def screen():
    """Varian terbaik menurut VALIDASI saja: fraksi seed lulus syarat, lalu rata-rata %both, lalu RMS CTE validasi."""
    res = {v: val_summary(f"car_opt2_{v}") for v in VARIANTS if os.path.exists(f"{OUT}/val_select_car_opt2_{v}.json")}
    best = max(res, key=lambda v: (res[v]["n_gate"] / res[v]["n"], res[v]["both"], -res[v]["cte"]))
    json.dump(dict(results=res, chosen=best), open(f"{OUT}/screen.json", "w"), indent=1)
    for v, r in res.items():
        print(f"{v:7s} {DESC[v]:22s} syarat {r['n_gate']}/{r['n']}  both {r['both']*100:4.1f} %  CTE {r['cte']:.2f}  HE {r['he']:.2f}  "
              f"osc maks {r['osc_max']:.2f}  {'<- TERPILIH' if v == best else ''}")
    return best


def evalreal(prefix, procs=None):
    p = f"{OUT}/rl_real_{prefix}.json"
    old = json.load(open(p)) if os.path.exists(p) else {"per_seed": {}, "rows": []}
    cks = [f"runs/{prefix}_s{s}/val_best.pt" for s in seeds_of(prefix)]
    todo = [c for c in cks if c not in old["per_seed"]]
    with F._pool(procs) as pool:
        rows = pool.map(F._real_job, [(("rl", ck), s) for ck in todo for s in F.NOISE_SEEDS], chunksize=2)
    per = dict(old["per_seed"], **{ck: F.agg([r for r in rows if r["spec"][1] == ck]) for ck in todo})
    per = {c: per[c] for c in cks}
    json.dump(dict(per_seed=per, mean=O._mean3(per, cks), rows=old["rows"] + rows), open(p, "w"), indent=1)
    for ck in cks:
        r = per[ck]
        print(f"   {ck}: CTE {r['cte_rms_cm']:.2f}  HE {r['he_rms_deg']:.2f}  lock {r['lock_%']:.2f}  osc maks {r['osc_max']:.2f}  "
              f"lulus {r['pass']*100:.0f} %")


def testset(prefixes, procs=None):
    import final_he as H
    p = f"{OUT}/testset.json"
    old = json.load(open(p)) if os.path.exists(p) else {"per_spec": {}, "rows": []}
    specs = [("stanley", k) for k in F.KAK_KS] + [("rl", f"runs/{x}_s{s}/val_best.pt") for x in prefixes for s in seeds_of(x)]
    specs = [sp for sp in specs if f"{sp[0]}:{sp[1]}" not in old["per_spec"]]
    with F._pool(procs) as pool:
        rows = pool.map(H._test_job, [(sp, i) for sp in specs for i in range(H.N_TEST)], chunksize=2)
    per = dict(old["per_spec"], **{f"{sp[0]}:{sp[1]}": F.agg([r for r in rows if r["spec"] == list(sp)]) for sp in specs})
    json.dump(dict(per_spec=per, rows=old["rows"] + rows, n=H.N_TEST), open(p, "w"), indent=1)
    print(f"testset: {len(rows)} episode baru")


def _beats_real(x, k1):
    b = O._beats(x, k1)
    b["osc"] = x["osc_max"] <= OSC_REAL
    return b


def report():
    sr = json.load(open(f"{O.SRC}/stanley_real.json"))["per_k"]
    k1 = sr["1.0"]
    scr = json.load(open(f"{OUT}/screen.json")) if os.path.exists(f"{OUT}/screen.json") else {}
    best = scr.get("chosen")
    prefixes = [("car_opt_a", "basis car_opt_a (tanpa CAPS/filter)", f"{O.OUT}/rl_real_car_opt_a.json")] + \
        [(f"car_opt2_{v}", DESC[v], f"{OUT}/rl_real_car_opt2_{v}.json") for v in VARIANTS]
    hdr = ("| Kontroler | RMS CTE [cm] | RMS HE [°] | lock [%] | osc mean (maks) [°] | max \\|α\\| [°] | δ maks [°] | "
           "lulus KAK (seed terburuk) | target? |")
    L = ["# Opt2: kestabilan PPO-L (basis car_opt_a) dengan CAPS / filter orde-1", "",
         "Target: SEMUA seed osc maks ≤ 2° di lintasan nyata, DAN rata-rata seed: RMS CTE < Stanley k=1, RMS HE < Stanley k=1, "
         "lock ≥ Stanley, lulus KAK 100 %. Kolom target per seed = CTE/HE/lock/lulus/osc ≤ 2° untuk seed itu.", "",
         "Checkpoint `val_best.pt` dipilih dengan aturan validasi yang SAMA dengan car_opt (set validasi car_opt, berpasangan dengan "
         "Stanley k = 1, syarat lulus ≥ Stanley & osc maks ≤ 2°, lalu % path CTE<Stanley DAN HE<Stanley, lalu RMS CTE). "
         f"Varian 5 seed dipilih dari screening 2 seed menurut validasi saja: **{best}**.", ""]
    if scr:
        L += ["## 0. Screening (validasi, 2 seed; tidak memakai lintasan nyata)", "",
              "| varian | isi | seed lulus syarat | % path CTE&HE < Stanley | CTE val [cm] | HE val [°] | osc maks val [°] |",
              "|---|---|---|---|---|---|---|"]
        for v, r in scr["results"].items():
            L.append(f"| {'**' + v + '**' if v == best else v} | {DESC[v]} | {r['n_gate']}/{r['n']} | {r['both']*100:.1f} | "
                     f"{r['cte']:.2f} | {r['he']:.2f} | {r['osc_max']:.2f} |")
        L += ["", "Stanley k = 1 di set validasi: lulus 67 %, CTE 4.55 cm, HE 14.01°.", ""]
    L += ["## 1. Lintasan nyata (sim preset car, 0.11 m/s, dengan noise, 10 seed noise)", "", hdr,
          "|---|---|---|---|---|---|---|---|---|"]
    for k in F.KAK_KS:
        L.append(O._row(f"Stanley k = {k} (KAK)", sr[str(k)], True, "–"))
    overlay = []
    cols = ["tab:orange", "tab:green", "tab:purple", "tab:brown", "tab:pink", "tab:olive", "tab:cyan"]
    marks = ["s", "D", "^", "P", "X", "v", "o"]
    summary = {}
    for j, (pre, desc, path) in enumerate(prefixes):
        if not os.path.exists(path):
            continue
        d = json.load(open(path))
        per = d["per_seed"]
        m = O._mean3(per, list(per))
        b = O._beats(m, k1)
        b["osc"] = all(x["osc_max"] <= OSC_REAL for x in per.values())
        ok = all(b.values())
        summary[pre] = dict(mean=m, target=ok, n=len(per), all_osc=b["osc"])
        name = f"PPO-L {pre} ({desc}, {len(per)} seed)"
        L.append(O._row(f"**{name}**" if pre == f"car_opt2_{best}" else name, m, True, O._yn(b)))
        for ck, x in per.items():
            L.append(O._row(f"&nbsp;&nbsp;`{ck}`", x, False, O._yn(_beats_real(x, k1))))
        overlay.append(dict(label=f"{pre.replace('car_opt2_', 'opt2 ').replace('car_opt_a', 'opt a')} ({len(per)} seed)",
                            color=cols[j % len(cols)], marker=marks[j % len(marks)],
                            seeds=[(x["cte_rms_cm"], x["he_rms_deg"]) for x in per.values()],
                            mean=(m["cte_rms_cm"], m["he_rms_deg"])))
    L.append("")
    if os.path.exists(f"{OUT}/testset.json"):
        per_t = json.load(open(f"{OUT}/testset.json"))["per_spec"]
        t1 = per_t["stanley:1.0"]
        L += ["## 2. Set uji 40 path (final_he.test_paths, parameter nominal, 0.11 m/s)", "",
              "Rata-rata 40 episode per seed; mean ± std antar seed. Stanley sendiri tidak lulus 100 % di set ini, jadi syarat "
              "lulus = ≥ Stanley k = 1.", "", hdr, "|---|---|---|---|---|---|---|---|---|"]
        for k in F.KAK_KS:
            L.append(O._row(f"Stanley k = {k}", per_t[f"stanley:{k}"], False, "–"))
        for pre, desc, _ in prefixes:
            cks = [k[3:] for k in per_t if k.startswith(f"rl:runs/{pre}_s")]
            if not cks:
                continue
            per = {c: per_t[f"rl:{c}"] for c in cks}
            m = O._mean3(per, cks)
            b = O._beats(m, t1)
            b["pass_"] = m["pass"] >= t1["pass"]
            b["osc"] = all(x["osc_max"] <= OSC_REAL for x in per.values())
            L.append(O._row(f"PPO-L {pre} ({len(cks)} seed)", m, True, O._yn(b)))
            for c in cks:
                x = per[c]
                bb = _beats_real(x, t1)
                bb["pass_"] = x["pass"] >= t1["pass"]
                L.append(O._row(f"&nbsp;&nbsp;`{c}`", x, False, O._yn(bb)))
        L.append("")
    json.dump(summary, open(f"{OUT}/opt2_summary.json", "w"), indent=1)
    open(f"{OUT}/opt2_table.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    if overlay:
        F._plot_pareto(O.SRC, json.load(open(f"{O.SRC}/pareto_diagnostic.json"))["points"], overlay, png=f"{OUT}/pareto_cte_he.png",
                       title="Lintasan nyata 0.11 m/s: Stanley, checkpoint lama (abu-abu), car_opt_a dan varian opt2\n"
                             "(isi = mean seed, kosong = per seed; 10 seed noise)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["select", "screen", "evalreal", "testset", "report"])
    ap.add_argument("--runs", default="car_opt2_f03")
    ap.add_argument("--procs", type=int, default=None)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.what == "select":
        for r in a.runs.split(","):
            select(r, a.procs)
    elif a.what == "screen":
        screen()
    elif a.what == "evalreal":
        for r in a.runs.split(","):
            evalreal(r, a.procs)
    elif a.what == "testset":
        testset([r for r in a.runs.split(",") if r], a.procs)
    else:
        report()


if __name__ == "__main__":
    main()

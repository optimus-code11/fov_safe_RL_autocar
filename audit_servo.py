"""Audit asumsi gain servo (TANPA training ulang): evaluasi kontroler di lintasan nyata (0.11 m/s, 10 seed noise) di bawah
hipotesis gain A/B/C (hasil `python validate_car.py --stage servo`, d = 2) x skenario {nominal, bias log, offset roda +/-2 deg}.

  python validate_car.py --stage servo      # fit -> results/car/audit_servo/fit_servo.json
  python audit_servo.py eval                # -> results/car/audit_servo/eval.json
  python audit_servo.py report              # -> results/car/audit_servo.md

Setup = final.py / final_opt (lintasan photo36@0.003, pose awal hasil validasi, tanpa ROI); yang diubah HANYA g_left, g_right,
wheel_offset_deg, dan bias pengukuran (bias_cte, bias_he_deg; pose awal tanpa offset statis, seperti validate_car.simulate).
"""
import argparse
import json
import os
import time

import numpy as np

import final as F

OUT_DIR = "results/car/audit_servo"
D_FIT = 2
CAPS = [f"runs/car_opt2_t05s05_s{s}/val_best.pt" for s in range(1, 6)]
CTRLS = [("stanley", 1.0)] + [("rl", c) for c in CAPS] + [("rl", "runs/car_opt_a_s2/val_best.pt"),
                                                          ("rl", "runs/car_final_c3_s1/val_best.pt")]
SCEN = {"nominal": {}, "bias": dict(bias=True), "off+2": dict(off=2.0), "off-2": dict(off=-2.0)}
OSC_MAX = 2.0


def hyp_params():
    res = json.load(open(f"{OUT_DIR}/fit_servo.json"))["results"]
    return {r["hyp"]: r["params"] for r in res if r["d"] == D_FIT}


def _job(args):
    hyp, gl, gr, scen, spec, seed = args
    from car_env import PiStanley, run_car_episode
    from config import PRESETS
    from controllers import RLPolicy
    from evaluate_car import kak
    from optionB import TRACK, scen_kw
    from validate_car import real_track_env
    sc = SCEN[scen]
    kw = scen_kw("penuh", 0)
    kw.update(g_left=gl, g_right=gr, wheel_offset_deg=sc.get("off", 0.0))
    bias = sc.get("bias", False)
    if bias:
        from validate_car import STATIC_CTE, STATIC_HE_DEG
        kw.update(bias_cte=STATIC_CTE, bias_he_deg=STATIC_HE_DEG)
    if spec[0] == "stanley":
        cfg, ctl = PRESETS["car"](**kw), PiStanley(k=float(spec[1]))
    else:
        cfg, ctl = PRESETS["car_train"](**kw), RLPolicy(spec[1])
    env = real_track_env(cfg, track_mode=TRACK, v_override=F.V_REAL, init_static=not bias)
    m = kak(run_car_episode(env, ctl, seed=seed))
    m["pass"] = bool(m["kak_lulus"] and m["selesai"])
    return dict(hyp=hyp, scen=scen, spec=list(spec), seed=seed, **m)


def evaluate(procs=None):
    hp = hyp_params()
    jobs = [(h, p["gL"], p["gR"], sc, spec, s) for h, p in hp.items() for sc in SCEN for spec in CTRLS for s in F.NOISE_SEEDS]
    t0 = time.time()
    with F._pool(procs) as pool:
        rows = pool.map(_job, jobs, chunksize=2)
    res = {}
    for h in hp:
        for sc in SCEN:
            for spec in CTRLS:
                rr = [r for r in rows if r["hyp"] == h and r["scen"] == sc and r["spec"] == list(spec)]
                res[f"{h}|{sc}|{spec[0]}:{spec[1]}"] = F.agg(rr)
    json.dump(dict(per=res, params=hp, rows=rows), open(f"{OUT_DIR}/eval.json", "w"), indent=1)
    print(f"audit: {len(rows)} episode, {time.time() - t0:.0f} s")
    # cek: hipotesis A nominal Stanley == results/car/final/stanley_real.json (setup sama, gain hasil fit d=2)
    old = json.load(open("results/car/final/stanley_real.json"))["per_k"]["1.0"]
    new = res["A|nominal|stanley:1.0"]
    print(f"cek A nominal Stanley k=1: CTE {new['cte_rms_cm']:.4f} vs {old['cte_rms_cm']:.4f}, HE {new['he_rms_deg']:.4f} vs "
          f"{old['he_rms_deg']:.4f}")


def report():
    fit = json.load(open(f"{OUT_DIR}/fit_servo.json"))
    ev = json.load(open(f"{OUT_DIR}/eval.json"))
    per, hp = ev["per"], ev["params"]
    real = fit["real"]
    L = ["# Audit asumsi gain servo (tanpa training ulang)", "",
         "Model aktuator simulator: sudut roda = g_L·δ (δ > 0, kiri) / g_R·δ (δ < 0, kanan) + offset, setelah RateLimiter, saturasi 25° "
         "dan delay. Asumsi sekarang (A) memakai g_R = 3·g_L, sesuai rasio µs/° config Pi (6.0/2.0). Rasio ini **belum diverifikasi fisik**.", "",
         "## a. Fit ulang log run identifikasi (`python validate_car.py --stage servo`, `audit_servo/fit_servo.json`)", "",
         "Lintasan `photo@0.003`, Nelder-Mead sama dengan tahap A validasi (parameter bebas: gain + s_off + c_v). J = Δδ/1° + ΔCTE/1 cm + "
         "ΔHE/3° + |Δ jarak berhenti|/5 cm. ΔCTE, ΔHE, Δδ = RMS beda sinyal sim vs log (dihaluskan, fungsi jarak tempuh).",
         f"Log nyata: RMS CTE {real['cte_rms_cm']:.2f} cm, RMS HE {real['he_rms_deg']:.2f}°, δ terkirim maks {real['steer_max_deg']:.1f}°.", "",
         "| hipotesis | d | J | ΔCTE [cm] | ΔHE [°] | Δδ [°] | g_L | g_R | sim RMS CTE / HE | roda pada δ = +25° / −25° |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    names = {"A": "A: g_R = 3 g_L", "B": "B: simetris g", "C": "C: g_L, g_R bebas"}
    for r in sorted(fit["results"], key=lambda r: (r["hyp"], r["d"])):
        p, t, s = r["params"], r["terms"], r["sim"]
        L.append(f"| {names[r['hyp']]} | {r['d']} | {r['J']:.2f} | {t['cte']:.2f} | {3 * t['he']:.2f} | {t['delta']:.2f} | {p['gL']:.3f} | "
                 f"{p['gR']:.3f} | {s['cte_rms_cm']:.2f} / {s['he_rms_deg']:.2f} | +{r['wheel_at_25']['left_deg']:.1f}° / "
                 f"−{r['wheel_at_25']['right_deg']:.1f}° |")
    L += ["", "## b. Kontroler di lintasan nyata di bawah tiap hipotesis (gain d = 2, 0.11 m/s, 10 seed noise)", "",
          "Skenario: nominal; **bias** = bias pengukuran log (+0.011 m, −2.8°) dengan pose awal tanpa offset statis; **off±2** = offset "
          "sudut roda ±2°. CAPS = car_opt2_t05s05, mean ± std 5 seed (osc maks = maks semua seed & seed noise). Kolom terakhir untuk CAPS: "
          "CTE ≤ Stanley / HE setara-atau-lebih-baik (≤ Stanley + 0.2°, ~std seed noise Stanley) / lulus 100 % semua seed / osc maks ≤ 2°.", ""]
    hdr = "| skenario | kontroler | RMS CTE [cm] | RMS HE [°] | lock [%] | osc maks [°] | δ maks [°] | lulus | CAPS: CTE / HE / lulus / osc |"
    summary = {}
    for h in hp:
        L += [f"### Hipotesis {names[h]} (g_L {hp[h]['gL']:.3f}, g_R {hp[h]['gR']:.3f})", "", hdr, "|---|---|---|---|---|---|---|---|---|"]
        for sc in SCEN:
            st = per[f"{h}|{sc}|stanley:1.0"]
            L.append(f"| {sc} | Stanley k = 1.0 | {st['cte_rms_cm']:.2f} | {st['he_rms_deg']:.2f} | {st['lock_%']:.2f} | {st['osc_max']:.2f} | "
                     f"{st['steer_maks_deg']:.1f} | {st['pass']*100:.0f} % | |")
            cp = [per[f"{h}|{sc}|rl:{c}"] for c in CAPS]
            mean = lambda k: float(np.mean([x[k] for x in cp]))           # noqa: E731
            std = lambda k: float(np.std([x[k] for x in cp]))             # noqa: E731
            osc = max(x["osc_max"] for x in cp)
            pmin = min(x["pass"] for x in cp)
            ok = dict(cte=mean("cte_rms_cm") <= st["cte_rms_cm"], he=mean("he_rms_deg") <= st["he_rms_deg"] + 0.2,
                      pass_=pmin >= 1.0, osc=osc <= OSC_MAX)
            summary[f"{h}|{sc}"] = dict(ok, all=all(ok.values()), caps_cte=mean("cte_rms_cm"), caps_he=mean("he_rms_deg"),
                                        st_cte=st["cte_rms_cm"], st_he=st["he_rms_deg"])
            yn = " / ".join("ya" if v else "**tidak**" for v in ok.values())
            L.append(f"| {sc} | PPO-L CAPS (5 seed) | {mean('cte_rms_cm'):.2f} ± {std('cte_rms_cm'):.2f} | {mean('he_rms_deg'):.2f} ± "
                     f"{std('he_rms_deg'):.2f} | {mean('lock_%'):.2f} | {osc:.2f} | {mean('steer_maks_deg'):.1f} | "
                     f"{mean('pass')*100:.0f} % (min {pmin*100:.0f} %) | {yn} |")
            for c, lab in (("runs/car_opt_a_s2/val_best.pt", "PPO-L opt_a_s2"), ("runs/car_final_c3_s1/val_best.pt", "PPO-L c3_s1")):
                x = per[f"{h}|{sc}|rl:{c}"]
                L.append(f"| {sc} | {lab} | {x['cte_rms_cm']:.2f} | {x['he_rms_deg']:.2f} | {x['lock_%']:.2f} | {x['osc_max']:.2f} | "
                         f"{x['steer_maks_deg']:.1f} | {x['pass']*100:.0f} % | |")
        L.append("")
    json.dump(summary, open(f"{OUT_DIR}/summary.json", "w"), indent=1)
    open(f"{OUT_DIR}/report_tables.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    print("\nRingkasan CAPS:")
    for k, v in summary.items():
        print(f"  {k:12s} semua kriteria: {v['all']}  (CTE {v['caps_cte']:.2f} vs {v['st_cte']:.2f}, HE {v['caps_he']:.2f} vs {v['st_he']:.2f})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["eval", "report"])
    ap.add_argument("--procs", type=int, default=None)
    a = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    evaluate(a.procs) if a.what == "eval" else report()

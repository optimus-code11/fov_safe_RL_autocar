"""Opt3: PPO-L di preset car_n3 (noise Des 2026 + lock hilang >= 8 frame seperti Pi), CAPS spasial x w_dact, 3 seed.
Training: results/car/opt3/train.sh. Hasil -> results/car/opt3/.

  python opt3.py val_ref                         # Stanley k=1 di set validasi car_n3 (60 path, seed 99000+)
  python opt3.py select --runs car_n3_cs1_wd100  # gerbang gain statis -> validasi -> runs/<run>_s<k>/val_best.pt
  python opt3.py choose                          # model terpilih dari 12 val_best (validasi saja)
  python opt3.py real                            # Stanley + semua val_best di lintasan nyata (sim car_n3, 10 seed noise)
  python opt3.py export                          # model terpilih -> deploy/models/policy_car_n3_<nama>.npz + uji
  python opt3.py report                          # summary.md + gambar

Pemilihan checkpoint (urutan = prioritas; set validasi saja, BUKAN set uji 40 path dan BUKAN lintasan nyata):
  0. gerbang gain statis (tools/static_gain.py): |delta_30| <= 2 x Stanley-Pi dan |delta_30 - delta_10| < 1 deg
  1. RMS CTE <= Stanley
  2. laju setir rata-rata dan sd(d delta) per frame <= 1.2 x Stanley
  3. tidak ada osilasi > 2 deg di 0.2-1 Hz (amplitudo Hann maks per episode, maks atas episode)
  4. jumlah lock putus dan jumlah berhenti per episode <= Stanley
  lalu: semua 1-4 lolos > jumlah yang lolos > RMS CTE terkecil.
Log mobil tidak dipakai di sini.
"""
import argparse
import glob
import json
import os
import shutil
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "tools"))
OUT = "results/car/opt3"
PRESET = "car_n3"
VAL_SEED0 = 99_000
N_VAL = 60
REAL_SEEDS = tuple(range(10))
V_REAL = 0.11
VARIANTS = ("car_n3_cs1_wd100", "car_n3_cs1_wd200", "car_n3_cs2_wd100", "car_n3_cs2_wd200")
VARIANT_DESC = {"car_n3_cs1_wd100": "caps_s 1.0, w_dact 100", "car_n3_cs1_wd200": "caps_s 1.0, w_dact 200",
                "car_n3_cs2_wd100": "caps_s 2.0, w_dact 100", "car_n3_cs2_wd200": "caps_s 2.0, w_dact 200"}
SEEDS = (1, 2, 3)
OSC_BAND = (0.2, 1.0)
OSC_MAX = 2.0
SMOOTH_FACTOR = 1.2
KAPPA_CURVE = 1.0          # [1/m] frame "tikungan": |kappa path| >= 1/m (R <= 1 m)


def _pool(procs=None):
    from multiprocessing import Pool
    return Pool(procs or os.cpu_count())


# ----------------------------------------------------------------------------- metrik
def band_amp_deg(t, delta_rad, f_lo, f_hi):
    """Amplitudo komponen frekuensi terbesar di [f_lo, f_hi] Hz pada sinyal setir (Hann, seperti analyze_run.osc_amp_deg)."""
    if len(t) < 32:
        return np.nan
    fs = 1.0 / np.median(np.diff(t))
    tu = np.arange(t[0], t[-1], 1 / fs)
    x = np.degrees(np.interp(tu, t, delta_rad))
    x = x - x.mean()
    w = np.hanning(len(x))
    amp = 2 * np.abs(np.fft.rfft(x * w)) / w.sum()
    f = np.fft.rfftfreq(len(x), 1 / fs)
    m = (f >= f_lo) & (f <= f_hi)
    return float(amp[m].max()) if m.any() else np.nan


def ep_metrics(lg, path):
    from evaluate_car import kak
    m = kak(lg)
    t, ds = lg["t"], lg["delta_sent"]
    lock = lg["has_lock"] > 0.5
    dd = np.degrees(np.diff(ds))
    st = lg["stopped"] > 0.5
    k_path = np.gradient(np.unwrap(path.heading), path.s)
    ks = np.interp(lg["s"], path.s, k_path)
    cur = np.abs(ks) >= KAPPA_CURVE
    he_geo = np.degrees(np.abs(lg["psi"]))
    he_det = np.degrees(np.abs(lg["he_meas"]))
    cl = cur & lock
    return dict(cte=m["cte_rms_cm"], he=m["he_rms_deg"], lock=m["lock_%"], osc1=m["osc_amp_deg_>1Hz"],
                passed=bool(m["kak_lulus"] and m["selesai"]), failed=bool(lg["failed"]), reached=bool(lg["reached"]),
                rate=float(np.mean(np.abs(dd) / np.diff(t))), sd_dd=float(np.std(dd)),
                osc_band=band_amp_deg(t, ds, *OSC_BAND), drops=int(np.sum(lock[:-1] & ~lock[1:])),
                stops=int(np.sum(st[1:] & ~st[:-1])), steer_max=float(np.degrees(np.abs(ds).max())),
                he_curve_rms_geo=float(np.sqrt(np.mean(he_geo[cur] ** 2))) if cur.any() else np.nan,
                he_curve_max_geo=float(he_geo[cur].max()) if cur.any() else np.nan,
                he_curve_p95_det=float(np.percentile(he_det[cl], 95)) if cl.any() else np.nan,
                curve_frac=float(cur.mean()), steps=int(len(t) - 1))


AGG_MEAN = ("cte", "he", "lock", "rate", "sd_dd", "drops", "stops", "failed", "passed", "he_curve_rms_geo",
            "he_curve_max_geo", "he_curve_p95_det", "steer_max", "osc1")


def agg(rows):
    s = {k: float(np.nanmean([float(r[k]) for r in rows])) for k in AGG_MEAN}
    s["osc_band_max"] = float(np.nanmax([r["osc_band"] for r in rows]))
    s["osc_band_mean"] = float(np.nanmean([r["osc_band"] for r in rows]))
    s["n"] = len(rows)
    return s


def criteria(s, st):
    """Kriteria 1-4 (urutan prioritas) terhadap Stanley st (agregat set yang sama)."""
    return {"1_cte": s["cte"] <= st["cte"],
            "2_halus": s["rate"] <= SMOOTH_FACTOR * st["rate"] and s["sd_dd"] <= SMOOTH_FACTOR * st["sd_dd"],
            "3_osc": s["osc_band_max"] <= OSC_MAX,
            "4_lock": s["drops"] <= st["drops"] and s["stops"] <= st["stops"]}


def sel_key(s, st):
    c = criteria(s, st)
    return (all(c.values()), tuple(c.values()), -s["cte"])


# ----------------------------------------------------------------------------- validasi
def _val_job(args):
    ck, i = args
    from car_env import CarEnv, PiStanley, run_car_episode
    from config import PRESETS
    from controllers import RLPolicy
    env = CarEnv(PRESETS[PRESET]())       # DR penuh car_n3; path + parameter + noise ditentukan seed (sama untuk semua)
    ctl = PiStanley(k=1.0) if ck == "stanley:1.0" else RLPolicy(ck)
    lg = run_car_episode(env, ctl, seed=VAL_SEED0 + i)
    return dict(ck=ck, i=i, kind=env.path_kind, **ep_metrics(lg, env.path))


def val_ref(a):
    t0 = time.time()
    with _pool(a.procs) as p:
        rows = p.map(_val_job, [("stanley:1.0", i) for i in range(N_VAL)], chunksize=1)
    os.makedirs(OUT, exist_ok=True)
    s = agg(rows)
    json.dump(dict(rows=rows, agg=s), open(f"{OUT}/val_ref_stanley_k1.json", "w"), indent=1)
    print(f"Stanley k=1 validasi car_n3 ({N_VAL} path, {time.time() - t0:.0f} s): " + _fmt(s))


def _ref():
    return json.load(open(f"{OUT}/val_ref_stanley_k1.json"))["agg"]


def _fmt(s):
    return (f"CTE {s['cte']:.2f} HE {s['he']:.2f} rate {s['rate']:.1f} sd_dd {s['sd_dd']:.2f} osc[0.2-1Hz] maks {s['osc_band_max']:.2f} "
            f"putus {s['drops']:.1f} berhenti {s['stops']:.2f} gagal {100 * s['failed']:.0f}% lulus {100 * s['passed']:.0f}% "
            f"HEtikungan(geo) rms {s['he_curve_rms_geo']:.1f} maks {s['he_curve_max_geo']:.1f}")


def _gate_job(ck):
    from static_gain import gate
    g = gate(ck)
    return ck, g


def select(a):
    st = _ref()
    for prefix in a.runs:
        rep = dict(stanley_k1=st, rule=__doc__.split("Pemilihan checkpoint")[1].split("Log mobil")[0].strip())
        for s in SEEDS:
            d = f"runs/{prefix}_s{s}"
            if not os.path.exists(f"{d}/last.pt"):
                print(f"{d}: belum ada last.pt, lewati")
                continue
            cks = [c.replace("\\", "/") for c in sorted(glob.glob(f"{d}/ckpt_*.pt"))] + [f"{d}/best.pt", f"{d}/last.pt"]
            t0 = time.time()
            with _pool(a.procs) as p:
                gates = dict(p.map(_gate_job, cks))
            ok = [c for c in cks if gates[c]["passed"]]
            sc = {}
            if ok:
                with _pool(a.procs) as p:
                    rows = p.map(_val_job, [(ck, i) for ck in ok for i in range(N_VAL)], chunksize=2)
                sc = {ck: agg([x for x in rows if x["ck"] == ck]) for ck in ok}
            chosen = max(ok, key=lambda c: sel_key(sc[c], st)) if ok else None
            if chosen:
                shutil.copyfile(chosen, f"{d}/val_best.pt")
            rep[f"s{s}"] = dict(gates=gates, scores=sc, chosen=chosen,
                                criteria={c: criteria(sc[c], st) for c in sc})
            msg = (f"{os.path.basename(chosen)} kriteria {criteria(sc[chosen], st)} | " + _fmt(sc[chosen])) if chosen else \
                "TIDAK ADA checkpoint lolos gerbang"
            print(f"{d}: gerbang {len(ok)}/{len(cks)}, {time.time() - t0:.0f} s -> {msg}", flush=True)
        json.dump(rep, open(f"{OUT}/val_select_{prefix}.json", "w"), indent=1)


def _all_val_best():
    out = []
    for v in VARIANTS:
        p = f"{OUT}/val_select_{v}.json"
        if not os.path.exists(p):
            continue
        d = json.load(open(p))
        for s in SEEDS:
            r = d.get(f"s{s}")
            if r and r["chosen"]:
                out.append(dict(variant=v, seed=s, ck=r["chosen"], val=r["scores"][r["chosen"]],
                                crit=r["criteria"][r["chosen"]],
                                gate_pass=sum(g["passed"] for g in r["gates"].values()), gate_n=len(r["gates"])))
    return out


def choose(_):
    st = _ref()
    vb = _all_val_best()
    best = max(vb, key=lambda x: sel_key(x["val"], st))
    name = f"{best['variant'].replace('car_n3_', '')}_s{best['seed']}"
    res = dict(chosen=best, name=name, rule="kriteria validasi yang sama dengan pemilihan checkpoint (sel_key)")
    json.dump(res, open(f"{OUT}/chosen.json", "w"), indent=1)
    print(f"terpilih: {best['variant']} s{best['seed']} ({best['ck']}), kriteria {best['crit']} | " + _fmt(best["val"]))


# ----------------------------------------------------------------------------- lintasan nyata (sim)
def _real_job(args):
    spec, seed = args
    from car_env import PiStanley, run_car_episode
    from config import PRESETS
    from controllers import RLPolicy
    from optionB import PERIOD, TRACK
    from validate_car import real_track_env
    env = real_track_env(PRESETS[PRESET](dash_period=PERIOD), track_mode=TRACK, v_override=V_REAL)
    ctl = PiStanley(k=1.0) if spec == "stanley:1.0" else RLPolicy(spec)
    lg = run_car_episode(env, ctl, seed=seed)
    return dict(spec=spec, seed=seed, **ep_metrics(lg, env.path))


def real(a):
    specs = ["stanley:1.0"] + [x["ck"].replace(".pt", "").rsplit("/", 1)[0] + "/val_best.pt" for x in _all_val_best()]
    t0 = time.time()
    with _pool(a.procs) as p:
        rows = p.map(_real_job, [(sp, s) for sp in specs for s in REAL_SEEDS], chunksize=1)
    per = {sp: agg([r for r in rows if r["spec"] == sp]) for sp in specs}
    json.dump(dict(per_spec=per, rows=rows, seeds=REAL_SEEDS, v=V_REAL, preset=PRESET), open(f"{OUT}/real_eval.json", "w"),
              indent=1)
    print(f"lintasan nyata: {len(rows)} episode, {time.time() - t0:.0f} s")
    for sp, s in per.items():
        print(f"  {sp:40s} " + _fmt(s))


# ----------------------------------------------------------------------------- ekspor
def export(_):
    import subprocess
    from export_policy_npz import export as ex
    from static_gain import gate
    ch = json.load(open(f"{OUT}/chosen.json"))
    ck = os.path.dirname(ch["chosen"]["ck"]) + "/val_best.pt"
    out = f"deploy/models/policy_car_n3_{ch['name']}.npz"
    if os.path.exists(out):
        raise SystemExit(f"{out} sudah ada (tidak ditimpa)")
    ex(ck, out)
    g = gate(out)
    py = sys.executable
    td = subprocess.run([py, "tests/test_deploy.py", "--ckpt", ck], capture_output=True, text=True)
    last = [ln for ln in td.stdout.splitlines() if ln.strip()]
    res = dict(ckpt=ck, npz=out, gate=g, test_deploy=last[-3:], test_deploy_ok=td.returncode == 0 and "[OK]" in td.stdout)
    json.dump(res, open(f"{OUT}/export.json", "w"), indent=1)
    print(f"-> {out}; gerbang {'LOLOS' if g['passed'] else 'TIDAK'} (rasio {g['max_ratio']:.2f}, rayapan {g['max_creep']:.2f}); "
          f"test_deploy: {last[-3:]}")


# ----------------------------------------------------------------------------- laporan
def traces(spec_list, seed=0):
    from car_env import PiStanley, run_car_episode
    from config import PRESETS
    from controllers import RLPolicy
    from optionB import PERIOD, TRACK
    from validate_car import real_track_env
    out = {}
    for lab, sp in spec_list:
        env = real_track_env(PRESETS[PRESET](dash_period=PERIOD), track_mode=TRACK, v_override=V_REAL)
        ctl = PiStanley(k=1.0) if sp == "stanley:1.0" else RLPolicy(sp)
        out[lab] = (run_car_episode(env, ctl, seed=seed), env.path)
    return out


def plot_traces(chosen_ck, path_png, seed=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tr = traces([("Stanley k=1 (Pi)", "stanley:1.0"), ("PPO-L terpilih", chosen_ck)], seed=seed)
    fig, ax = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
    for (lab, (lg, path)), c in zip(tr.items(), ("k", "C3")):
        s = lg["s"]
        lk = lg["has_lock"] > 0.5
        ax[0].plot(s[lk], 100 * lg["cte_meas"][lk], c, lw=0.8, label=lab)
        ax[1].plot(s[lk], np.degrees(lg["he_meas"][lk]), c, lw=0.8)
        ax[2].plot(s, np.degrees(lg["delta_sent"]), c, lw=0.8)
        ax[3].plot(s, (~lk).astype(float) + (0.0 if c == "k" else 1.2), c, lw=0.8)
    k_path = np.gradient(np.unwrap(path.heading), path.s)
    for a_ in ax[:3]:
        lo, hi = a_.get_ylim()
        a_.fill_between(path.s, lo, hi, where=np.abs(k_path) >= KAPPA_CURVE, color="0.9", zorder=0)
        a_.set_ylim(lo, hi)
        a_.grid(alpha=0.3)
    ax[0].axhspan(-5, 5, color="g", alpha=0.05)
    ax[0].set_ylabel("CTE detektor [cm]")
    ax[1].set_ylabel("HE detektor [deg]")
    ax[2].set_ylabel("delta terkirim [deg]")
    ax[3].set_ylabel("lock hilang\n(Stanley / PPO-L)")
    ax[3].set_yticks([])
    ax[3].set_xlabel("s sepanjang lintasan [m] (abu-abu: |kappa| >= 1/m)")
    ax[0].legend(fontsize=8)
    fig.suptitle(f"Lintasan nyata (sim car_n3, 0.11 m/s, seed noise {seed}); PPO-L = {chosen_ck}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path_png, dpi=110)


def plot_training(path_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lim = json.load(open("results/car/noise_dec/costs_car_n3.json"))["d_L"]
    fig, ax = plt.subplots(3, len(VARIANTS), figsize=(15, 8), sharex=True)
    summ = {}
    for j, v in enumerate(VARIANTS):
        for s in SEEDS:
            p = f"runs/{v}_s{s}/history.json"
            if not os.path.exists(p):
                continue
            h = json.load(open(p))
            x = np.array([r["steps"] for r in h]) / 1e6
            g = lambda k: np.array([np.nan if r.get(k) is None else r[k] for r in h], dtype=float)   # noqa: E731
            ax[0, j].plot(x, g("ep_cost"), lw=0.7, label=f"s{s}")
            ax[1, j].plot(x, g("lam"), lw=0.7)
            ax[2, j].plot(x, g("reach_rate"), lw=0.7)
            tail = h[-len(h) // 4:]
            summ[f"{v}_s{s}"] = dict(Jc=float(np.nanmean([np.nan if r["ep_cost"] is None else r["ep_cost"] for r in tail])),
                                     lam=h[-1]["lam"], reach=float(np.nanmean([np.nan if r["reach_rate"] is None else r["reach_rate"] for r in tail])))
        ax[0, j].axhline(lim, c="k", ls="--", lw=0.8)
        ax[0, j].set_title(VARIANT_DESC[v], fontsize=9)
        ax[0, j].legend(fontsize=7)
    for i, yl in enumerate(("J_C (frame tanpa lock)", "lambda", "selesai")):
        ax[i, 0].set_ylabel(yl)
    for a_ in ax.ravel():
        a_.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path_png, dpi=100)
    return summ, lim


def report(_):
    st = _ref()
    vb = _all_val_best()
    ch = json.load(open(f"{OUT}/chosen.json"))
    rl = json.load(open(f"{OUT}/real_eval.json"))["per_spec"]
    ex = json.load(open(f"{OUT}/export.json")) if os.path.exists(f"{OUT}/export.json") else None
    tsum, lim = plot_training(f"{OUT}/training.png")
    ck_ch = os.path.dirname(ch["chosen"]["ck"]) + "/val_best.pt"
    plot_traces(ck_ch, f"{OUT}/lintasan_nyata_cte_he_delta.png")
    from static_gain import gate
    L = ["# Opt3: PPO-L di car_n3 (noise Des 2026, lock hilang >= 8 frame seperti Pi) vs Stanley k = 1", ""]
    yes = lambda b: "✓" if b else "✗"   # noqa: E731
    L += [f"Model terpilih: **{ch['chosen']['variant']} s{ch['chosen']['seed']}** ({ck_ch} = `{os.path.basename(ch['chosen']['ck'])}`)"
          + (f" -> `{ex['npz']}`" if ex else ""), ""]
    L += ["Pemilihan (set validasi car_n3, 60 path, seed 99000+; bukan set uji 40 path, bukan lintasan nyata): gerbang gain statis "
          "-> (1) RMS CTE ≤ Stanley -> (2) laju setir dan sd(Δδ)/frame ≤ 1.2× Stanley -> (3) osilasi 0.2–1 Hz ≤ 2° -> "
          "(4) lock putus dan berhenti per episode ≤ Stanley -> RMS CTE terkecil.", "",
          "## Training (25 % iterasi terakhir)", "", f"Batas cost d_L = {lim} (0.95 × J_C Stanley di car_n3). `training.png`.", "",
          "| run | J_C | λ akhir | selesai |", "|---|---|---|---|"]
    for k, x in tsum.items():
        L.append(f"| {k} | {x['Jc']:.1f} | {x['lam']:.2f} | {x['reach']:.2f} |")
    L += ["", "## Gerbang gain statis + validasi (val_best per seed)", "",
          "Gerbang = jumlah checkpoint (ckpt_*, best, last) yang lolos. Kriteria: 1 CTE, 2 kehalusan, 3 osilasi, 4 lock/berhenti.", "",
          "| varian | seed | gerbang | ckpt | CTE [cm] | HE [°] | laju [°/s] | sd Δδ [°] | osc 0.2–1 Hz maks [°] | putus/ep | berhenti/ep "
          "| gagal % | HE tikungan geo rms / maks [°] | 1 | 2 | 3 | 4 |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    L.append(f"| **Stanley k=1** | – | – | – | {st['cte']:.2f} | {st['he']:.2f} | {st['rate']:.1f} | {st['sd_dd']:.2f} | "
             f"{st['osc_band_max']:.2f} | {st['drops']:.1f} | {st['stops']:.2f} | {100 * st['failed']:.0f} | "
             f"{st['he_curve_rms_geo']:.1f} / {st['he_curve_max_geo']:.1f} | | | | |")
    for x in vb:
        s, c = x["val"], x["crit"]
        L.append(f"| {VARIANT_DESC[x['variant']]} | {x['seed']} | {x['gate_pass']}/{x['gate_n']} | {os.path.basename(x['ck'])} | "
                 f"{s['cte']:.2f} | {s['he']:.2f} | {s['rate']:.1f} | {s['sd_dd']:.2f} | {s['osc_band_max']:.2f} | {s['drops']:.1f} | "
                 f"{s['stops']:.2f} | {100 * s['failed']:.0f} | {s['he_curve_rms_geo']:.1f} / {s['he_curve_max_geo']:.1f} | "
                 + " | ".join(yes(c[k]) for k in ("1_cte", "2_halus", "3_osc", "4_lock")) + " |")
    for v in VARIANTS:
        p = f"{OUT}/val_select_{v}.json"
        if os.path.exists(p):
            d = json.load(open(p))
            for s in SEEDS:
                if d.get(f"s{s}") and not d[f"s{s}"]["chosen"]:
                    L.append(f"| {VARIANT_DESC[v]} | {s} | 0/{len(d[f's{s}']['gates'])} | – | tidak ada checkpoint lolos gerbang | | | | | | | | | | | | |")
    L += ["", "## Gerbang gain statis val_best (CTE −2.5 / −2 / +2 cm, he 0, v_obs 0.11, 30 langkah)", "",
          "| model | δ_30 [°] (−2.5 / −2 / +2 cm) | rasio maks vs Stanley-Pi | rayapan maks \\|δ30−δ10\\| [°] | gerbang |", "|---|---|---|---|---|"]
    gtab = [("caps_s5 (lama)", "deploy/models/policy_car_opt2_caps_s5.npz"), ("opt_a_s2 (lama)", "deploy/models/policy_car_opt_a_s2.npz")]
    gtab += [(f"{x['variant'].replace('car_n3_', '')} s{x['seed']}", os.path.dirname(x["ck"]) + "/val_best.pt") for x in vb]
    for lab, pth in gtab:
        g = gate(pth)
        L.append(f"| {lab} | " + " / ".join(f"{r['d30']:.2f}" for r in g["rows"]) +
                 f" | {g['max_ratio']:.2f} | {g['max_creep']:.2f} | {'lolos' if g['passed'] else 'tidak'} |")
    L += ["", f"Stanley-Pi: −3.84 / −3.03 / +3.03°.", "",
          "## Lintasan nyata (sim car_n3, 0.11 m/s, 10 seed noise; hanya pelaporan, tidak dipakai untuk memilih)", "",
          "| kontroler | CTE [cm] | HE [°] | laju [°/s] | sd Δδ [°] | osc 0.2–1 Hz maks [°] | putus/run | berhenti/run | gagal % | lulus KAK % "
          "| HE tikungan geo rms / maks [°] | HE tikungan detektor p95 [°] | δ maks [°] |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for sp, s in rl.items():
        lab = "Stanley k=1" if sp.startswith("stanley") else sp.replace("runs/car_n3_", "").replace("/val_best.pt", "")
        if os.path.dirname(ch["chosen"]["ck"]) in sp:
            lab = f"**{lab} (terpilih)**"
        L.append(f"| {lab} | {s['cte']:.2f} | {s['he']:.2f} | {s['rate']:.1f} | {s['sd_dd']:.2f} | {s['osc_band_max']:.2f} | "
                 f"{s['drops']:.1f} | {s['stops']:.2f} | {100 * s['failed']:.0f} | {100 * s['passed']:.0f} | "
                 f"{s['he_curve_rms_geo']:.1f} / {s['he_curve_max_geo']:.1f} | {s['he_curve_p95_det']:.1f} | {s['steer_max']:.1f} |")
    L += ["", "Grafik CTE / HE / δ / lock satu lintasan mirip nyata: `lintasan_nyata_cte_he_delta.png`.", ""]
    if ex:
        L += ["## Ekspor", "", f"- `{ex['npz']}` dari `{ex['ckpt']}`", f"- gerbang gain statis pada .npz: "
              f"{'lolos' if ex['gate']['passed'] else 'TIDAK lolos'} (rasio {ex['gate']['max_ratio']:.2f}, rayapan {ex['gate']['max_creep']:.2f}°)",
              f"- `tests/test_deploy.py`: {' / '.join(ex['test_deploy'])}", ""]
    extra = f"{OUT}/notes.md"
    if os.path.exists(extra):
        L += [open(extra, encoding="utf-8").read()]
    open(f"{OUT}/summary.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("val_ref", "choose", "real", "export", "report"):
        x = sp.add_parser(c)
        x.add_argument("--procs", type=int)
    x = sp.add_parser("select")
    x.add_argument("--runs", nargs="+", default=list(VARIANTS))
    x.add_argument("--procs", type=int)
    a = ap.parse_args()
    {"val_ref": val_ref, "select": select, "choose": choose, "real": real, "export": export, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()

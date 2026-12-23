"""Opt3: PPO-L di preset car_n3 (noise kondisi nyata R1/R2 + lock hilang >= 8 frame seperti Pi), CAPS spasial x w_dact, 3 seed.
Training: results/car/opt3/train.sh. Hasil -> results/car/opt3/.

  python opt3.py val_ref                         # Stanley k=1 di set validasi car_n3 (60 path, seed 99000+)
  python opt3.py select --runs car_n3_cs1_wd100  # gerbang gain statis -> validasi -> runs/<run>_s<k>/val_best.pt
  python opt3.py choose                          # model terpilih dari 12 val_best (validasi saja)
  python opt3.py real                            # Stanley + semua val_best di lintasan nyata (sim car_n3, 10 seed noise)
  python opt3.py clean                           # terpilih vs caps_s5/opt_a_s2/Stanley di kondisi lama (car_opt, noise lama)
  python opt3.py export                          # model terpilih -> deploy/models/policy_car_n3_<nama>.npz + uji
  python opt3.py report                          # summary.md + gambar

Pemilihan checkpoint (urutan = prioritas; set validasi saja, BUKAN set uji 40 path dan BUKAN lintasan nyata):
  0. gerbang gain statis (tools/static_gain.py): |delta_30| <= 2 x Stanley-Pi dan |delta_30 - delta_10| < 1 deg
  1. RMS CTE <= Stanley
  2. laju setir rata-rata dan sd(d delta) per frame <= 1.2 x Stanley
  3. tidak ada osilasi > 2 deg di 0.2-1 Hz (amplitudo Hann maks per episode, maks atas episode)
  4. jumlah lock putus dan jumlah berhenti per episode <= Stanley
  5. persentase episode gagal <= Stanley + 2 poin (ditambahkan setelah select pertama; `rescore` menerapkannya ulang
     dari skor validasi yang tersimpan, tanpa simulasi ulang)
  lalu: semua 1-5 lolos > pola kriteria (urutan prioritas) > RMS CTE terkecil.
Log mobil tidak dipakai di sini.

Analisis kegagalan (hanya pelaporan, tidak mengubah training):
  python opt3.py rescore        # kriteria 5 -> val_best per seed (pilihan lama disimpan sebagai chosen_k1_4)
  python opt3.py ckpt_fail      # tingkat gagal validasi SEMUA checkpoint (termasuk yang tidak lolos gerbang)
  python opt3.py fail_cause     # lokasi berhenti > 3 s + cek insentif "menyerah" (cost terminal vs cost lanjut)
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
    return Pool(procs or os.cpu_count(), maxtasksperchild=40)   # worker diganti berkala (MemoryError di select 16 proses)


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
            "4_lock": s["drops"] <= st["drops"] and s["stops"] <= st["stops"],
            "5_gagal": s["failed"] <= st["failed"] + FAIL_MARGIN + 1e-9}


CRIT_KEYS = ("1_cte", "2_halus", "3_osc", "4_lock", "5_gagal")
FAIL_MARGIN = 0.02


def wilson(k, n, z=1.96):
    """Interval kepercayaan 95 % Wilson untuk proporsi k/n -> (lo, hi)."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float(max(0.0, c - h)), float(min(1.0, c + h)))


def fail_ci(s):
    k = int(round(s["failed"] * s["n"]))
    return k, s["n"], wilson(k, s["n"])


def sel_key(s, st):
    c = criteria(s, st)
    return (all(c.values()), tuple(c.values()), -s["cte"])


# ----------------------------------------------------------------------------- validasi
def _val_job(args):
    """(ck, i[, preset, seed0]): default = set validasi car_n3 (seed 99000+)."""
    ck, i = args[:2]
    preset = args[2] if len(args) > 2 else PRESET
    seed0 = args[3] if len(args) > 3 else VAL_SEED0
    from car_env import CarEnv, PiStanley, run_car_episode
    from config import PRESETS
    from controllers import RLPolicy
    env = CarEnv(PRESETS[preset]())       # DR penuh preset; path + parameter + noise ditentukan seed (sama untuk semua)
    ctl = PiStanley(k=1.0) if ck == "stanley:1.0" else RLPolicy(ck)
    lg = run_car_episode(env, ctl, seed=seed0 + i)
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


# ----------------------------------------------------------------------------- kriteria 5 + analisis kegagalan
def rescore(_):
    """Terapkan kriteria 1-5 ke skor validasi yang tersimpan (val_select_*.json) -> val_best.pt per seed.
    Pilihan select pertama (kriteria 1-4) disimpan sebagai chosen_k1_4; tidak ada simulasi ulang."""
    st = _ref()
    for v in VARIANTS:
        p = f"{OUT}/val_select_{v}.json"
        if not os.path.exists(p):
            print(f"{p} tidak ada, lewati")
            continue
        d = json.load(open(p))
        for s in SEEDS:
            r = d.get(f"s{s}")
            if not r or not r["scores"]:
                continue
            r.setdefault("chosen_k1_4", r["chosen"])
            r["criteria"] = {c: criteria(sc, st) for c, sc in r["scores"].items()}
            r["chosen"] = max(r["scores"], key=lambda c: sel_key(r["scores"][c], st))
            shutil.copyfile(r["chosen"], f"runs/{v}_s{s}/val_best.pt")
            sc = r["scores"][r["chosen"]]
            k, n, (lo, hi) = fail_ci(sc)
            chg = "" if r["chosen"] == r["chosen_k1_4"] else f" (sebelumnya {os.path.basename(r['chosen_k1_4'])})"
            print(f"{v}_s{s}: {os.path.basename(r['chosen'])}{chg} | kriteria "
                  f"{''.join('1' if r['criteria'][r['chosen']][q] else '0' for q in CRIT_KEYS)} | gagal {k}/{n} "
                  f"[{100 * lo:.0f}-{100 * hi:.0f} %] CTE {sc['cte']:.2f}")
        d["rule"] = __doc__.split("Pemilihan checkpoint")[1].split("Log mobil")[0].strip()
        json.dump(d, open(p, "w"), indent=1)


def _ck_iter(ck):
    b = os.path.basename(ck)
    return int(b[5:9]) if b.startswith("ckpt_") else b.replace(".pt", "")


def ckpt_fail(a):
    """Agregat validasi car_n3 untuk SEMUA checkpoint tiap run (yang lolos gerbang diambil dari val_select_*.json,
    sisanya disimulasikan dengan set validasi yang sama). -> ckpt_val.json (disimpan per run)."""
    outp = f"{OUT}/ckpt_val.json"
    res = json.load(open(outp)) if os.path.exists(outp) else {}
    for v in VARIANTS:
        d = json.load(open(f"{OUT}/val_select_{v}.json"))
        for s in SEEDS:
            run = f"{v}_s{s}"
            r = d.get(f"s{s}")
            if not r or run in res:
                continue
            todo = [ck for ck in r["gates"] if ck not in r["scores"]]
            t0 = time.time()
            sc = dict(r["scores"])
            if todo:
                with _pool(a.procs) as p:
                    rows = p.map(_val_job, [(ck, i) for ck in todo for i in range(N_VAL)], chunksize=2)
                sc.update({ck: agg([x for x in rows if x["ck"] == ck]) for ck in todo})
            res[run] = {ck: dict(agg=sc[ck], gate=bool(r["gates"][ck]["passed"]), it=_ck_iter(ck)) for ck in r["gates"]}
            json.dump(res, open(outp, "w"), indent=1)
            print(f"{run}: {len(todo)} checkpoint baru disimulasikan, {time.time() - t0:.0f} s | gagal % per ckpt: " +
                  " ".join(f"{x['it']}:{100 * x['agg']['failed']:.0f}" for x in res[run].values()), flush=True)


REWARD_KEYS = ("w_alpha", "w_dact", "err_norm", "e_ref", "psi_ref_deg", "err_source", "w_psi", "w_e")


def _cause_job(args):
    """Satu episode validasi car_n3 dengan reward/cost per langkah + rincian episode gagal (berhenti > 3 s)."""
    ck, i = args
    from car_env import CarEnv, PiStanley
    from config import PRESETS
    from controllers import RLPolicy
    rw = {}
    if ck != "stanley:1.0":                 # reward training run ini (bobot reward tidak mengubah dinamika/noise)
        import torch
        ov = torch.load(ck, map_location="cpu", weights_only=False).get("cfg_overrides") or {}
        rw = {k: ov[k] for k in REWARD_KEYS if k in ov}
    env = CarEnv(PRESETS[PRESET](**rw))
    ctl = PiStanley(k=1.0) if ck == "stanley:1.0" else RLPolicy(ck)
    obs, info = env.reset(seed=VAL_SEED0 + i)
    keys = ("s", "psi", "ct", "he_meas", "cte_meas", "has_lock", "stopped", "t", "v")
    lg = {k: [info[k]] for k in keys}
    rew, cost = [], []
    done = False
    while not done:
        cmd = env.rl_command(ctl.act(obs)[0], getattr(ctl, "act_filter_beta", None)) if hasattr(ctl, "act") else float(ctl(env))
        obs, r, term, trunc, info = env.step_delta(cmd)
        for k in keys:
            lg[k].append(info[k])
        rew.append(r)
        cost.append(info["cost"])
        done = term or trunc
    lg = {k: np.array(x, dtype=float) for k, x in lg.items()}
    rew, cost = np.array(rew), np.array(cost)
    c = env.cfg
    failed = bool(info.get("failed", False))
    path = env.path
    out = dict(ck=ck, i=i, failed=failed, reached=bool(info.get("reached", False)), steps=len(rew), s_end=float(lg["s"][-1]),
               L=float(path.s[-1]), R_sum=float(rew.sum() + (c.fail_penalty if failed else 0.0)),
               C_sum=float(cost.sum() - (c.c_term if failed else 0.0)), c_term=float(c.c_term),
               fail_penalty=float(c.fail_penalty), lock_fail=False)
    if failed:
        st = lg["stopped"] > 0.5
        lock_fail = bool(st[-1])
        out["lock_fail"] = lock_fail
        k_path = np.gradient(np.unwrap(path.heading), path.s)
        if lock_fail:
            j = len(st) - 1
            while j > 0 and st[j - 1]:
                j -= 1                                        # frame mulai berhenti
            s0 = lg["s"][j]
            kap = float(np.interp(s0, path.s, k_path))
            win = (path.s >= s0) & (path.s <= s0 + c.vehicle.rho)
            kap_ahead = float(np.abs(k_path[win]).max()) if win.any() else abs(kap)
            pre = slice(max(0, j - 30), j + 1)                # 1 s sebelum berhenti
            lk = np.where(lg["has_lock"][:j + 1] > 0.5)[0]
            jl = int(lk[-1]) if len(lk) else 0
            out.update(s_stop=float(s0), frac_stop=float(s0 / path.s[-1]), kappa=kap, kappa_ahead_max=kap_ahead,
                       zone=("tikungan" if abs(kap) >= KAPPA_CURVE else
                             "lurus, tikungan dalam 0.4 m" if kap_ahead >= KAPPA_CURVE else "lurus"),
                       he_geo_stop=float(np.degrees(abs(lg["psi"][j]))),
                       he_geo_max_1s=float(np.degrees(np.abs(lg["psi"][pre]).max())),
                       cte_geo_stop=float(100 * abs(lg["ct"][j])),
                       he_det_lastlock=float(np.degrees(abs(lg["he_meas"][jl]))),
                       t_stop=float(lg["t"][j]), stop_len_s=float(lg["t"][-1] - lg["t"][j]))
    return out


def fail_cause(a):
    """Stanley + val_best tiap run pada set validasi car_n3: lokasi berhenti > 3 s dan cek insentif 'menyerah'.
    -> fail_cause.json. Hanya pelaporan."""
    specs = ["stanley:1.0"] + [f"runs/{v}_s{s}/val_best.pt" for v in VARIANTS for s in SEEDS
                               if os.path.exists(f"runs/{v}_s{s}/val_best.pt")]
    t0 = time.time()
    with _pool(a.procs) as p:
        rows = p.map(_cause_job, [(sp, i) for sp in specs for i in range(N_VAL)], chunksize=2)
    def rates(rr):
        n = sum(r["steps"] for r in rr)
        ok = [r for r in rr if r["reached"]]
        return dict(c_rate=sum(r["C_sum"] for r in rr) / n,             # cost/langkah (tanpa cost terminal)
                    c_rate_max=max(r["C_sum"] / r["steps"] for r in rr),  # laju cost episode terburuk
                    r_rate=sum(r["R_sum"] for r in rr) / n,             # reward/langkah (tanpa penalti gagal)
                    ds_step=float(np.mean([r["s_end"] / r["steps"] for r in ok])) if ok else np.nan)
    give = dict(stanley=rates([r for r in rows if r["ck"] == "stanley:1.0"]), gamma_c=0.99, gamma=0.99,
                per_spec={sp: rates([r for r in rows if r["ck"] == sp]) for sp in specs})
    gs = give["stanley"]
    # rinci per episode gagal karena berhenti > 3 s. Sisa langkah = sisa panjang path / laju maju rata-rata Stanley
    # (m/langkah, termasuk diam). Cost lanjut = laju cost Stanley x sisa langkah (permintaan), juga versi diskon gamma_c
    # (yang dipelajari critic cost) dan versi laju cost run itu sendiri. Reward lanjut = laju reward run itu sendiri.
    for r in rows:
        if r.get("lock_fail"):
            own = give["per_spec"][r["ck"]]
            n_rem = max(0.0, (r["L"] - r["s_end"]) / gs["ds_step"])
            disc = (1 - give["gamma_c"] ** n_rem) / (1 - give["gamma_c"])
            r.update(n_rem=n_rem, C_cont=gs["c_rate"] * n_rem, C_cont_disc=gs["c_rate"] * disc,
                     C_cont_own=own["c_rate"] * n_rem, C_cont_max=gs["c_rate_max"] * n_rem,
                     R_cont_own=own["r_rate"] * n_rem, R_cont_own_disc=own["r_rate"] * disc)
    json.dump(dict(rows=rows, give_up=give, kappa_curve=KAPPA_CURVE), open(f"{OUT}/fail_cause.json", "w"), indent=1)
    print(f"fail_cause: {len(rows)} episode, {time.time() - t0:.0f} s; Stanley cost/langkah {gs['c_rate']:.4f} "
          f"(maks episode {gs['c_rate_max']:.3f}), {gs['ds_step'] * 1000:.2f} mm/langkah")
    for sp in specs:
        rr = [r for r in rows if r["ck"] == sp]
        lf = [r for r in rr if r.get("lock_fail")]
        zones = {}
        for r in lf:
            zones[r["zone"]] = zones.get(r["zone"], 0) + 1
        cheaper = sum(r["C_cont"] > r["c_term"] for r in lf)
        print(f"  {sp:42s} gagal {sum(r['failed'] for r in rr)}/{len(rr)} (berhenti>3s {len(lf)}) zona {zones} | "
              f"cost terminal < cost lanjut: {cheaper}/{len(lf)}")


# ----------------------------------------------------------------------------- lintasan nyata (sim)
def _real_job(args):
    """(spec, seed[, preset]): lintasan nyata, default noise car_n3."""
    spec, seed = args[:2]
    preset = args[2] if len(args) > 2 else PRESET
    from car_env import PiStanley, run_car_episode
    from config import PRESETS
    from controllers import RLPolicy
    from optionB import PERIOD, TRACK
    from validate_car import real_track_env
    env = real_track_env(PRESETS[preset](dash_period=PERIOD), track_mode=TRACK, v_override=V_REAL)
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


# ----------------------------------------------------------------------------- kondisi bersih (preset lama)
OLD_VAL_SEED0 = 98_000      # set validasi car_opt yang dipakai memilih caps_s5 / opt_a_s2 (results/car/opt, opt2)
OLD_REAL_PRESET = "car_train"   # noise lama di lintasan nyata (= evaluasi RL lama; tanpa lock putus-sambung, lost >= 8 gagal)
OLD_MODELS = (("caps_s5 (opt2, uji mobil)", "runs/car_opt2_t05s05_s5/val_best.pt"),
              ("opt_a_s2 (uji mobil)", "runs/car_opt_a_s2/val_best.pt"))


def clean(a):
    """Model terpilih vs caps_s5 / opt_a_s2 / Stanley di kondisi lama: validasi car_opt (60 path, seed 98000+) dan lintasan
    nyata dengan noise lama (car_train, 10 seed). Hanya pelaporan."""
    ch = json.load(open(f"{OUT}/chosen.json"))
    specs = [("Stanley k=1", "stanley:1.0")] + list(OLD_MODELS) + \
            [(f"{ch['name']} (terpilih, car_n3)", os.path.dirname(ch["chosen"]["ck"]) + "/val_best.pt")]
    t0 = time.time()
    with _pool(a.procs) as p:
        val = p.map(_val_job, [(sp, i, "car_opt", OLD_VAL_SEED0) for _, sp in specs for i in range(N_VAL)], chunksize=2)
        rr = p.map(_real_job, [(sp, s, OLD_REAL_PRESET) for _, sp in specs for s in REAL_SEEDS], chunksize=1)
    res = {lab: dict(spec=sp, val_car_opt=agg([r for r in val if r["ck"] == sp]),
                     real_old_noise=agg([r for r in rr if r["spec"] == sp])) for lab, sp in specs}
    json.dump(res, open(f"{OUT}/clean_eval.json", "w"), indent=1)
    print(f"kondisi lama: {len(val) + len(rr)} episode, {time.time() - t0:.0f} s")
    for lab, x in res.items():
        print(f"  {lab:32s} val car_opt: " + _fmt(x["val_car_opt"]))
        print(f"  {'':32s} nyata lama : " + _fmt(x["real_old_noise"]))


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
            summ[f"{v}_s{s}"] = balance(h)
        ax[0, j].axhline(lim, c="k", ls="--", lw=0.8)
        ax[0, j].set_title(VARIANT_DESC[v], fontsize=9)
        ax[0, j].legend(fontsize=7)
    for i, yl in enumerate(("J_C (frame tanpa lock)", "lambda", "selesai")):
        ax[i, 0].set_ylabel(yl)
    for a_ in ax.ravel():
        a_.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path_png, dpi=100)
    # lambda per run (+ run lama car_opt2_t05s05_s5, batas 13.9, abu-abu putus-putus)
    old = json.load(open(f"runs/{OLD_REF_RUN}/history.json")) if os.path.exists(f"runs/{OLD_REF_RUN}/history.json") else None
    fig, ax = plt.subplots(1, len(VARIANTS), figsize=(16, 3.8), sharey=True)
    for j, v in enumerate(VARIANTS):
        for s in SEEDS:
            p = f"runs/{v}_s{s}/history.json"
            if os.path.exists(p):
                h = json.load(open(p))
                ax[j].plot(np.array([r["steps"] for r in h]) / 1e6, [r["lam"] for r in h], lw=0.8, label=f"s{s}")
        if old:
            ax[j].plot(np.array([r["steps"] for r in old]) / 1e6, [r["lam"] for r in old], c="0.6", ls="--", lw=0.8,
                       label="caps_s5 lama (d 13.9)")
        ax[j].set_title(VARIANT_DESC[v], fontsize=9)
        ax[j].set_xlabel("langkah [juta]")
        ax[j].grid(alpha=0.3)
        ax[j].legend(fontsize=7)
    ax[0].set_ylabel("lambda (PID)")
    fig.tight_layout()
    fig.savefig(os.path.join(os.path.dirname(path_png), "lambda.png"), dpi=100)
    if old:
        summ["(lama) car_opt2_t05s05_s5"] = balance(old)
    return summ, lim


OLD_REF_RUN = "car_opt2_t05s05_s5"


def balance(h):
    """Ringkasan 25 % iterasi terakhir: J_C, R, lambda (akhir, maks, tren), dan skala lambda J_C / |R| per episode."""
    def g(rows, k):
        return np.array([np.nan if r.get(k) is None else r[k] for r in rows], dtype=float)
    n = len(h)
    tail = h[-n // 4:]
    lam = g(h, "lam")
    Jc, R = float(np.nanmean(g(tail, "ep_cost"))), float(np.nanmean(g(tail, "ep_return")))
    lam_t = float(np.nanmean(g(tail, "lam")))
    # tren lambda: rata-rata 10 % terakhir dikurangi rata-rata 10 % sebelum 25 % terakhir
    trend = float(np.nanmean(lam[-max(1, n // 10):]) - np.nanmean(lam[int(0.65 * n):int(0.75 * n)]))
    return dict(Jc=Jc, R=R, lam=float(lam[-1]), lam_max=float(np.nanmax(lam)), lam_tail=lam_t, lam_trend=trend,
                frac_lam0=float(np.mean(g(tail, "lam") <= 1e-9)), scale=lam_t * Jc / max(abs(R), 1e-9),
                reach=float(np.nanmean(g(tail, "reach_rate"))), len=float(np.nanmean(g(tail, "ep_len"))))


def _spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1]) if len(x) > 2 and np.std(ry) > 0 else np.nan


def _ckpt_series(run, cv):
    """[(iterasi, agg, lolos_gerbang, ck)] untuk ckpt_* dan last.pt (best.pt tidak punya iterasi tetap), urut iterasi."""
    h = json.load(open(f"runs/{run}/history.json"))
    out = []
    for ck, x in cv[run].items():
        it = x["it"] if isinstance(x["it"], int) else (h[-1]["iter"] if x["it"] == "last" else None)
        if it is not None:
            out.append((it, x["agg"], x["gate"], ck))
    return sorted(out, key=lambda z: z[0]), h


def plot_ckpt_fail(path_png, st, chosen_by_run):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cv = json.load(open(f"{OUT}/ckpt_val.json"))
    fig, ax = plt.subplots(len(SEEDS), len(VARIANTS), figsize=(17, 10), sharex=True, sharey=True)
    for j, v in enumerate(VARIANTS):
        for i, s in enumerate(SEEDS):
            run, a_ = f"{v}_s{s}", ax[i, j]
            if run not in cv:
                continue
            ser, h = _ckpt_series(run, cv)
            it = np.array([z[0] for z in ser])
            f = np.array([100 * z[1]["failed"] for z in ser])
            ci = np.array([wilson(*fail_ci(z[1])[:2]) for z in ser]) * 100
            gate = np.array([z[2] for z in ser])
            a_.errorbar(it, f, yerr=[f - ci[:, 0], ci[:, 1] - f], fmt="none", ecolor="C3", alpha=0.4, lw=0.8)
            a_.plot(it, f, "-", c="C3", lw=0.8)
            a_.plot(it[gate], f[gate], "o", c="C3", ms=4, label="gagal validasi (lolos gerbang)")
            a_.plot(it[~gate], f[~gate], "o", mfc="w", c="C3", ms=4, label="gagal validasi (tidak lolos gerbang)")
            ch = chosen_by_run.get(run)
            for z in ser:
                if z[3] == ch:
                    a_.plot(z[0], 100 * z[1]["failed"], "*", c="k", ms=11, label="val_best")
            hit = np.array([r["iter"] for r in h])
            tr = 100 * (1 - np.array([np.nan if r.get("reach_rate") is None else r["reach_rate"] for r in h], dtype=float))
            k = 15
            trs = np.convolve(np.nan_to_num(tr), np.ones(k) / k, mode="same")
            a_.plot(hit, trs, c="0.6", lw=0.8, label="1 − selesai, training (rata-rata 15 it)")
            a_.axhline(100 * (st["failed"] + FAIL_MARGIN), c="g", ls=":", lw=0.9, label="Stanley + 2 poin")
            a_.set_ylim(-2, 100)
            a_.grid(alpha=0.3)
            b = a_.twinx()
            b.plot(hit, [r["lam"] for r in h], c="C0", lw=0.8, label="λ")
            b.set_ylim(0, 60)
            b.tick_params(axis="y", colors="C0", labelsize=7)
            a_.set_title(f"{VARIANT_DESC[v]}  s{s}", fontsize=9)
            if i == len(SEEDS) - 1:
                a_.set_xlabel("iterasi")
            if j == 0:
                a_.set_ylabel("gagal [%]")
            if i == 0 and j == 0:
                hs, ls = a_.get_legend_handles_labels()
                hb, lb = b.get_legend_handles_labels()
                a_.legend(hs + hb, ls + lb, fontsize=6, loc="upper left")
    fig.suptitle("Tingkat gagal validasi car_n3 per checkpoint (60 episode, Wilson 95 %) dan λ (biru, sumbu kanan)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path_png, dpi=100)


def fail_sections(st):
    """Bagian laporan: tren gagal per checkpoint, insentif menyerah, penyebab kegagalan."""
    L = []
    med = lambda xs: float(np.median(xs)) if len(xs) else np.nan   # noqa: E731
    chosen_by_run = {}
    for v in VARIANTS:
        p = f"{OUT}/val_select_{v}.json"
        if os.path.exists(p):
            d = json.load(open(p))
            for s in SEEDS:
                if d.get(f"s{s}") and d[f"s{s}"]["chosen"]:
                    chosen_by_run[f"{v}_s{s}"] = d[f"s{s}"]["chosen"]
    lam_tail = {}
    for v in VARIANTS:
        for s in SEEDS:
            p = f"runs/{v}_s{s}/history.json"
            if os.path.exists(p):
                lam_tail[f"{v}_s{s}"] = balance(json.load(open(p)))["lam_tail"]
    if os.path.exists(f"{OUT}/ckpt_val.json"):
        plot_ckpt_fail(f"{OUT}/gagal_lambda_per_ckpt.png", st, chosen_by_run)
        cv = json.load(open(f"{OUT}/ckpt_val.json"))
        L += ["", "## Tingkat gagal per checkpoint selama training", "",
              "`gagal_lambda_per_ckpt.png`: tingkat gagal validasi car_n3 (60 episode, set yang sama dengan seleksi) untuk SEMUA "
              "checkpoint, termasuk yang tidak lolos gerbang (lingkaran kosong), dengan interval Wilson 95 %, λ (sumbu kanan) dan "
              "1 − selesai di training (abu-abu). ρ = korelasi Spearman gagal vs iterasi (> 0 = gagal naik seiring training).", "",
              "| run | gagal it 25 | it 100 | it 250 | it 475 | last | min (it) | ρ(gagal, iterasi) | ρ(gagal, λ di ckpt) |",
              "|---|---|---|---|---|---|---|---|---|"]
        for run in cv:
            ser, h = _ckpt_series(run, cv)
            byit = {z[0]: 100 * z[1]["failed"] for z in ser}
            lam_at = {r["iter"]: r["lam"] for r in h}
            its = [z[0] for z in ser]
            fs = [100 * z[1]["failed"] for z in ser]
            lams = [lam_at.get(i_, np.nan) for i_ in its]
            imin = its[int(np.argmin(fs))]
            g = lambda i_: f"{byit[i_]:.0f}" if i_ in byit else "–"   # noqa: E731
            L.append(f"| {run.replace('car_n3_', '')} | {g(25)} | {g(100)} | {g(250)} | {g(475)} | {g(h[-1]['iter'])} | "
                     f"{min(fs):.0f} ({imin}) | {_spearman(its, fs):+.2f} | {_spearman(lams, fs):+.2f} |")
    if not os.path.exists(f"{OUT}/fail_cause.json"):
        return L
    fc = json.load(open(f"{OUT}/fail_cause.json"))
    rows, give = fc["rows"], fc["give_up"]
    gs = give["stanley"]
    specs = list(dict.fromkeys(r["ck"] for r in rows))
    lab = lambda sp: "Stanley k=1" if sp.startswith("stanley") else sp.replace("runs/car_n3_", "").replace("/val_best.pt", "")  # noqa: E731
    c_term = rows[0]["c_term"]
    fp = rows[0]["fail_penalty"]
    be = c_term / gs["c_rate"]
    L += ["", "## Cek insentif \"menyerah\" (gagal karena diam > 3 s)", "",
          f"Cost per langkah = 1 bila frame tanpa lock; gagal menambah cost terminal c_term = {c_term:g} (dan reward −{fp:g}). "
          f"Laju cost Stanley di set validasi = **{gs['c_rate']:.3f} /langkah** (episode terburuk {gs['c_rate_max']:.3f}), laju maju "
          f"{1000 * gs['ds_step']:.2f} mm/langkah (termasuk diam). Sisa langkah = sisa panjang path / laju maju Stanley. "
          f"Cost lanjut = laju cost Stanley × sisa langkah. Titik impas: c_term = cost lanjut pada sisa {be:.0f} langkah "
          f"(≈ {be * gs['ds_step']:.2f} m); bila sisa path lebih panjang dari itu, gagal **lebih murah** daripada melanjutkan.", "",
          "Diskon: critic cost belajar dengan γ_c = 0.99, sehingga cost lanjut yang 'dirasakan' policy paling besar "
          f"laju × 1/(1−γ_c) = {gs['c_rate'] * 100:.1f}, sedangkan cost terminal {c_term:g} diterima utuh di langkah gagal.", "",
          "Reward: laju reward per langkah run itu sendiri (bobot reward training run tersebut, tanpa penalti gagal). Bila negatif, "
          "setiap langkah tambahan menurunkan return; untung Lagrangian dari menyerah = (−penalti − R lanjut) − λ (c_term − C lanjut), "
          "λ = rata-rata 25 % iterasi terakhir. > 0 berarti gagal lebih awal menaikkan objektif PPO-L.", "",
          "| kontroler | gagal diam>3 s | sisa langkah (median) | C lanjut (median) | c_term < C lanjut | C lanjut diskon (median) "
          "| reward/langkah run | R lanjut (median) | λ | untung Lagrangian menyerah (median) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for sp in specs:
        lf = [r for r in rows if r["ck"] == sp and r.get("lock_fail")]
        rr = give["per_spec"][sp]["r_rate"]
        run = lab(sp)
        lam = lam_tail.get(f"car_n3_{run}", np.nan)
        gain = [(-fp - r["R_cont_own"]) - lam * (c_term - r["C_cont"]) for r in lf]
        cheaper = sum(r["C_cont"] > c_term for r in lf)
        is_st = sp.startswith("stanley")
        rr_s = "–" if is_st else f"{rr:.2f}"
        rc_s = "–" if is_st or not lf else f"{med([r['R_cont_own'] for r in lf]):.0f}"
        lam_s = "–" if np.isnan(lam) else f"{lam:.1f}"
        gain_s = "–" if is_st or not lf else f"{med(gain):+.0f}"
        mf = lambda k, f: f"{med([r[k] for r in lf]):{f}}" if lf else "–"   # noqa: E731
        L.append(f"| {run} | {len(lf)}/{N_VAL} | {mf('n_rem', '.0f')} | {mf('C_cont', '.1f')} | "
                 f"{cheaper}/{len(lf)} | {mf('C_cont_disc', '.1f')} | {rr_s} | {rc_s} | {lam_s} | {gain_s} |")
    L += ["", "Usulan (belum diterapkan, menunggu keputusan): cost terminal sebanding sisa episode, misalnya "
          "c_term = c_maks × sisa langkah dengan c_maks = 1 (batas atas cost indikator) atau = laju cost terburuk Stanley "
          f"({gs['c_rate_max']:.3f}); penalti reward gagal juga sebanding sisa langkah (mis. |laju reward run| × sisa langkah), "
          "atau reward per langkah digeser agar tidak negatif. Dengan begitu gagal tidak pernah lebih murah daripada menyelesaikan "
          "lintasan, baik dari sisi cost maupun reward.", ""]
    L += ["## Penyebab kegagalan: di mana mobil diam > 3 s", "",
          f"Frame mulai diam (lock hilang ≥ 8 frame). Zona: tikungan = |κ path| ≥ {KAPPA_CURVE:g}/m di posisi mobil; "
          "'lurus, tikungan ≤ 0.4 m' = mobil di lurus tetapi ada |κ| ≥ 1/m dalam 0.4 m di depan (titik pandang rho). "
          "|HE| geo = heading error sebenarnya saat mulai diam; |HE| detektor = nilai terukur di frame terakhir yang masih lock.", "",
          "| kontroler | n | tikungan | lurus, tikungan ≤ 0.4 m | lurus | posisi s/L (median) | \\|HE\\| geo saat diam [°] (median) "
          "| \\|HE\\| geo maks 1 s sebelum [°] | \\|HE\\| detektor lock terakhir [°] | \\|CTE\\| geo [cm] |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    pooled = []
    for sp in specs + ["__rl__"]:
        lf = pooled if sp == "__rl__" else [r for r in rows if r["ck"] == sp and r.get("lock_fail")]
        if sp not in ("__rl__",) and not sp.startswith("stanley"):
            pooled += lf
        if not lf:
            L.append(f"| {lab(sp) if sp != '__rl__' else 'semua RL'} | 0 | | | | | | | | |")
            continue
        z = lambda nm: sum(r["zone"] == nm for r in lf)   # noqa: E731
        L.append(f"| {'**semua RL (12 val_best)**' if sp == '__rl__' else lab(sp)} | {len(lf)} | {z('tikungan')} | "
                 f"{z('lurus, tikungan dalam 0.4 m')} | {z('lurus')} | {med([r['frac_stop'] for r in lf]):.2f} | "
                 f"{med([r['he_geo_stop'] for r in lf]):.1f} | {med([r['he_geo_max_1s'] for r in lf]):.1f} | "
                 f"{med([r['he_det_lastlock'] for r in lf]):.1f} | {med([r['cte_geo_stop'] for r in lf]):.1f} |")
    return L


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
    L = ["# Opt3: PPO-L di car_n3 (noise kondisi nyata R1/R2, lock hilang >= 8 frame seperti Pi) vs Stanley k = 1", ""]
    yes = lambda b: "✓" if b else "✗"   # noqa: E731
    L += [f"Model terpilih: **{ch['chosen']['variant']} s{ch['chosen']['seed']}** ({ck_ch} = `{os.path.basename(ch['chosen']['ck'])}`)"
          + (f" -> `{ex['npz']}`" if ex else ""), ""]
    if os.path.exists(f"{OUT}/ringkasan.md"):            # temuan yang ditulis tangan (interpretasi tabel di bawah)
        L += [open(f"{OUT}/ringkasan.md", encoding="utf-8").read().strip(), ""]
    L += ["Pemilihan (set validasi car_n3, 60 path, seed 99000+; bukan set uji 40 path, bukan lintasan nyata): gerbang gain statis "
          "-> (1) RMS CTE ≤ Stanley -> (2) laju setir dan sd(Δδ)/frame ≤ 1.2× Stanley -> (3) osilasi 0.2–1 Hz ≤ 2° -> "
          "(4) lock putus dan berhenti per episode ≤ Stanley -> (5) episode gagal ≤ Stanley + 2 poin -> RMS CTE terkecil. "
          "Kriteria 5 ditambahkan setelah select pertama dan diterapkan ulang pada skor validasi tersimpan (`opt3.py rescore`).", "",
          "## Training dan λ (25 % iterasi terakhir)", "",
          f"Batas cost d_L = {lim} (0.95 × J_C Stanley di car_n3), sebelumnya 13.9 di car_opt. `training.png` (J_C, λ, selesai) dan "
          "`lambda.png` (λ per run, abu-abu = run lama caps_s5). Tren λ = rata-rata 10 % terakhir − rata-rata iterasi 65–75 % "
          "(> 0 = masih naik). Skala = λ·J_C / |R| per episode: bobot efektif cost relatif terhadap reward di advantage gabungan.", "",
          "| run | J_C | R | λ akhir | λ maks | tren λ | % iterasi λ = 0 | skala λ·J_C/\\|R\\| | selesai | panjang ep |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for k, x in tsum.items():
        L.append(f"| {k} | {x['Jc']:.1f} | {x['R']:.0f} | {x['lam']:.2f} | {x['lam_max']:.2f} | {x['lam_trend']:+.2f} | "
                 f"{100 * x['frac_lam0']:.0f} | {x['scale']:.3f} | {x['reach']:.2f} | {x['len']:.0f} |")
    gv = {}
    for x in vb:
        gv.setdefault(x["variant"], [0, 0])
        gv[x["variant"]][0] += x["gate_pass"]
        gv[x["variant"]][1] += x["gate_n"]
    for v in VARIANTS:
        p = f"{OUT}/val_select_{v}.json"
        if os.path.exists(p):
            d = json.load(open(p))
            for s in SEEDS:
                r = d.get(f"s{s}")
                if r and not r["chosen"]:
                    gv.setdefault(v, [0, 0])
                    gv[v][1] += len(r["gates"])
    L += ["", "## Checkpoint yang lolos gerbang gain statis per varian (3 seed × 21 kandidat)", "",
          "| varian | lolos / kandidat |", "|---|---|"]
    for v in VARIANTS:
        if v in gv:
            L.append(f"| {VARIANT_DESC[v]} | {gv[v][0]} / {gv[v][1]} ({100 * gv[v][0] / max(gv[v][1], 1):.0f} %) |")
    L += ["", "## Gerbang gain statis + validasi (val_best per seed)", "",
          "Gerbang = jumlah checkpoint (ckpt_*, best, last) yang lolos. Kriteria: 1 CTE, 2 kehalusan, 3 osilasi, 4 lock/berhenti, 5 gagal.", "",
          "| varian | seed | gerbang | ckpt | CTE [cm] | HE [°] | laju [°/s] | sd Δδ [°] | osc 0.2–1 Hz maks [°] | putus/ep | berhenti/ep "
          "| gagal k/n [Wilson 95 %] | HE tikungan geo rms / maks [°] | 1 | 2 | 3 | 4 | 5 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    k_, n_, (lo_, hi_) = fail_ci(st)
    L.append(f"| **Stanley k=1** | – | – | – | {st['cte']:.2f} | {st['he']:.2f} | {st['rate']:.1f} | {st['sd_dd']:.2f} | "
             f"{st['osc_band_max']:.2f} | {st['drops']:.1f} | {st['stops']:.2f} | {k_}/{n_} [{100 * lo_:.0f}–{100 * hi_:.0f} %] | "
             f"{st['he_curve_rms_geo']:.1f} / {st['he_curve_max_geo']:.1f} | | | | | |")
    for x in vb:
        s, c = x["val"], x["crit"]
        k_, n_, (lo_, hi_) = fail_ci(s)
        L.append(f"| {VARIANT_DESC[x['variant']]} | {x['seed']} | {x['gate_pass']}/{x['gate_n']} | {os.path.basename(x['ck'])} | "
                 f"{s['cte']:.2f} | {s['he']:.2f} | {s['rate']:.1f} | {s['sd_dd']:.2f} | {s['osc_band_max']:.2f} | {s['drops']:.1f} | "
                 f"{s['stops']:.2f} | {k_}/{n_} [{100 * lo_:.0f}–{100 * hi_:.0f} %] | "
                 f"{s['he_curve_rms_geo']:.1f} / {s['he_curve_max_geo']:.1f} | "
                 + " | ".join(yes(c.get(k)) for k in CRIT_KEYS) + " |")
    L += ["", f"Kriteria 5: gagal ≤ Stanley + {100 * FAIL_MARGIN:.0f} poin, yaitu ≤ {100 * (st['failed'] + FAIL_MARGIN):.1f} % "
          f"(dengan n = {N_VAL}: paling banyak {int(np.floor((st['failed'] + FAIL_MARGIN) * N_VAL + 1e-9))} episode gagal). "
          "Interval Wilson 95 % menunjukkan resolusi set validasi: dengan 60 episode, 0 gagal masih cocok dengan tingkat gagal "
          "sebenarnya sampai ~6 %. Catatan kriteria 4: episode yang gagal lebih pendek, sehingga putus/berhenti per episode "
          "bias ke bawah pada run yang sering gagal."]
    L += fail_sections(st)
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
    if os.path.exists(f"{OUT}/clean_eval.json"):
        ce = json.load(open(f"{OUT}/clean_eval.json"))
        L += ["## Kondisi bersih (preset lama): apakah model terpilih turun dibanding caps_s5?", "",
              "Validasi car_opt = 60 path seed 98000+ (set yang dipakai memilih caps_s5 / opt_a_s2; noise lama, lost ≥ 8 = gagal). "
              "Lintasan nyata noise lama = preset car_train (evaluasi RL lama), 10 seed. Hanya pelaporan.", "",
              "| kontroler | set | CTE [cm] | HE [°] | laju [°/s] | sd Δδ [°] | osc 0.2–1 Hz maks [°] | putus/ep | gagal % | lulus KAK % |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for lab, x in ce.items():
            for key, nm in (("val_car_opt", "validasi car_opt"), ("real_old_noise", "lintasan nyata, noise lama")):
                s = x[key]
                L.append(f"| {lab} | {nm} | {s['cte']:.2f} | {s['he']:.2f} | {s['rate']:.1f} | {s['sd_dd']:.2f} | "
                         f"{s['osc_band_max']:.2f} | {s['drops']:.1f} | {100 * s['failed']:.0f} | {100 * s['passed']:.0f} |")
        L.append("")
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
    for c in ("val_ref", "choose", "real", "clean", "export", "report", "rescore", "ckpt_fail", "fail_cause"):
        x = sp.add_parser(c)
        x.add_argument("--procs", type=int)
    x = sp.add_parser("select")
    x.add_argument("--runs", nargs="+", default=list(VARIANTS))
    x.add_argument("--procs", type=int)
    a = ap.parse_args()
    {"val_ref": val_ref, "select": select, "choose": choose, "real": real, "clean": clean, "export": export,
     "report": report, "rescore": rescore, "ckpt_fail": ckpt_fail, "fail_cause": fail_cause}[a.cmd](a)


if __name__ == "__main__":
    main()

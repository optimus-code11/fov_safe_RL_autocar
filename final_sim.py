"""Simulasi/visualisasi kontroler AKHIR (protokol uji mobil final_summary.md bagian 9) di lintasan nyata (sim preset car,
0.11 m/s, dengan noise): Stanley k = 1.0, PPO-L CAPS s5 (runs/car_opt2_t05s05_s5), PPO-L opt_a_s2 (runs/car_opt_a_s2).
Hasil -> results/car/final_sim/ (animasi/gambar lama di results/car/final/figs tidak ditimpa).

  python final_sim.py anim       # animasi 3 kontroler disejajarkan posisi s (seed noise 0)
  python final_sim.py fov        # animasi area pandang kamera: CAPS vs Stanley, opt_a_s2 vs Stanley (seed noise 0)
  python final_sim.py figs       # gambar statis: CTE/HE/delta vs s (seed 0) + metrik 10 seed noise
  python final_sim.py all

Episode = final.real_episode (setup yang sama dengan tabel evaluasi), jadi angka di animasi sama dengan rl_real_*.json.
"""
import argparse
import json
import math
import os

import numpy as np

import final as F
import final_figs as FF

OUT = "results/car/final_sim"
CAPS = "runs/car_opt2_t05s05_s5/val_best.pt"
OPTA = "runs/car_opt_a_s2/val_best.pt"
CTRLS = [("Stanley k=1.0", FF.K1, "#1f6fd1"), ("PPO-L CAPS s5", ("rl", CAPS), "#1a9e4b"),
         ("PPO-L opt_a_s2", ("rl", OPTA), "#d6372b")]
SEED = 0


def _runs(seed=SEED):
    from validate_car import _track
    tr = _track("photo36@0.003")
    P = tr["path"]
    runs = []
    for name, spec, col in CTRLS:
        r = FF._ep_job((spec, seed))
        r["idx"], r["sp"], r["e"] = FF.project(P, r["log"]["x"], r["log"]["y"])
        r.update(label=name, name=f"{name}  (RMS CTE {r['m']['cte_rms_cm']:.2f} cm, RMS HE {r['m']['he_rms_deg']:.2f}°)", col=col)
        runs.append(r)
    return tr, P, runs


def anim(seed=SEED):
    tr, P, runs = _runs(seed)
    note = ("Kontroler akhir untuk uji mobil (final_summary.md bagian 9). Waktu tiap mobil di posisi s ada di kotak teks; kotak zoom = "
            "skala asli. Rata-rata 10 seed noise: Stanley CTE 4.28 / HE 12.31; CAPS s5 4.02 / 12.27; opt_a_s2 3.49 / 12.17 "
            "(semua lulus KAK 100 %).")
    FF.animate_aligned(P, runs, f"{OUT}/anim_real_3kontroler_aligned_s.mp4",
                       f"Lintasan nyata (sim), 0.11 m/s, dengan noise (seed {seed}): Stanley vs PPO-L CAPS vs PPO-L opt_a_s2, "
                       "disejajarkan posisi s", note=note, dash=FF._dashes(P, tr["dash_s0"]))


def fov(seed=SEED):
    import final_fov as V
    from validate_car import _track
    tr = _track("photo36@0.003")
    P = tr["path"]
    prepared = {}
    for name, spec, col in CTRLS:
        env, lg, frames = V.run(spec, seed)
        prepared[name] = V.prepare(name, col, env, lg, frames, P, V.CamGeom(env.cam))
    st = prepared["Stanley k=1.0"]
    for name, tag in (("PPO-L CAPS s5", "caps_s5"), ("PPO-L opt_a_s2", "opt_a_s2")):
        runs = [st, prepared[name]]
        note = "  |  ".join(V.stats_line(r) for r in runs) + f"  |  Seed noise {seed}."
        V.animate(P, tr["dash_s0"], runs, f"{OUT}/anim_real_fov_{tag}_vs_stanley.mp4",
                  f"Lintasan nyata (sim), 0.11 m/s, dengan noise (seed {seed}): {name} vs Stanley k=1.0 + area pandang kamera", note)


def figs(procs=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _, P, runs = _runs(SEED)
    bnd = FF.bends(P)
    grid = np.arange(0.05, min(r["sp"][-1] for r in runs) - 0.01, 0.005)
    fig, ax = plt.subplots(4, 1, figsize=(12, 11), sharex=True)
    for r in runs:
        lg = r["log"]
        he = np.degrees(lg["he_meas"]).copy()
        he[lg["has_lock"] < 0.5] = np.nan
        ax[0].plot(grid, FF.on_grid(r["sp"], FF.det_cte(lg), grid), color=r["col"], lw=1.2, label=r["name"])
        ax[1].plot(grid, FF.on_grid(r["sp"], he, grid), color=r["col"], lw=1.2)
        ax[2].plot(grid, FF.on_grid(r["sp"], r["e"] * 100, grid), color=r["col"], lw=1.2)
        ax[3].plot(grid, FF.on_grid(r["sp"], np.degrees(lg["delta_sent"]), grid), color=r["col"], lw=1.2)
    for a_, yl in zip(ax, ("CTE detektor [cm]", "HE detektor [°]", "error lateral geometris [cm]", "δ terkirim [°]")):
        FF.shade_bends(a_, bnd, label=a_ is ax[0])
        a_.axhline(0, color="k", lw=0.5)
        a_.set_ylabel(yl)
        a_.grid(alpha=0.3)
    ax[0].axhspan(-5, 5, color="green", alpha=0.07)
    ax[0].legend(fontsize=8, loc="lower left")
    ax[-1].set_xlabel("posisi di lintasan s [m]")
    fig.suptitle(f"Lintasan nyata (sim), 0.11 m/s, dengan noise (seed {SEED}): kontroler akhir, sebagai fungsi posisi s")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_sinyal_vs_s.png", dpi=120)
    plt.close(fig)

    # metrik 10 seed noise (dari evaluasi tersimpan; setup sama)
    st = json.load(open("results/car/final/stanley_real.json"))["per_k"]["1.0"]
    caps = json.load(open("results/car/opt2/rl_real_car_opt2_t05s05.json"))["per_seed"][CAPS]
    opta = json.load(open("results/car/opt/rl_real_car_opt_a.json"))["per_seed"][OPTA]
    data = [("Stanley k=1.0", st, CTRLS[0][2]), ("PPO-L CAPS s5", caps, CTRLS[1][2]), ("PPO-L opt_a_s2", opta, CTRLS[2][2])]
    mets = [("cte_rms_cm", "RMS CTE [cm]"), ("he_rms_deg", "RMS HE [°]"), ("lock_%", "lock [%]"),
            ("osc_amp_deg_>1Hz", "osilasi >1 Hz [°]"), ("steer_maks_deg", "δ maks [°]"), ("max_alpha_deg", "maks |α| [°]")]
    fig, ax = plt.subplots(1, len(mets), figsize=(17, 4))
    for a_, (k, lab) in zip(ax, mets):
        for i, (n, d, c) in enumerate(data):
            a_.bar(i, d[k], yerr=d[k + "_std"], color=c, capsize=4)
            a_.text(i, d[k], f"{d[k]:.2f}", ha="center", va="bottom", fontsize=8)
        a_.set_xticks(range(len(data)))
        a_.set_xticklabels([n.replace("PPO-L ", "") for n, _, _ in data], rotation=20, fontsize=8)
        a_.set_title(lab, fontsize=10)
        a_.grid(alpha=0.3, axis="y")
        if k == "lock_%":
            a_.set_ylim(97.5, 99.0)
    ax[0].axhline(5, color="k", ls="--", lw=0.8)
    fig.suptitle("Lintasan nyata (sim), 0.11 m/s, dengan noise: mean ± std 10 seed noise (semua lulus KAK 100 %; garis putus = batas KAK 5 cm)")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_metrik_10seed.png", dpi=120)
    plt.close(fig)
    rows = {n: {k: d[k] for k, _ in mets} | {"osc_max": d["osc_max"], "pass": d["pass"]} for n, d, _ in data}
    rows["seed0_episode"] = {r["label"]: r["m"] for r in runs}
    json.dump(rows, open(f"{OUT}/metrik.json", "w"), indent=1, default=float)
    print("->", f"{OUT}/fig_sinyal_vs_s.png, fig_metrik_10seed.png, metrik.json")
    for r in runs:
        m = r["m"]
        print(f"  seed {SEED} {r['label']:16s}: CTE {m['cte_rms_cm']:.2f}  HE {m['he_rms_deg']:.2f}  lock {m['lock_%']:.2f}  "
              f"osc {m['osc_amp_deg_>1Hz']:.2f}  lulus {m['kak_lulus'] and r['reached']}")


# ----------------------------------------------------------------------------- ayunan setir lambat (tidak tertangkap osc > 1 Hz)
WEAVE_SPECS = [("stanley", 1.0)] + [("rl", f"runs/car_opt2_t05s05_s{s}/val_best.pt") for s in range(1, 6)] + \
    [("rl", OPTA), ("rl", "runs/car_final_c3_s1/val_best.pt")]


def _weave_job(args):
    spec, seed = args
    from validate_car import _track
    P = _track("photo36@0.003")["path"]
    lg = F.real_episode(spec, seed)
    idx, s, _ = FF.project(P, np.asarray(lg["x"]), np.asarray(lg["y"]))
    d = np.degrees(np.asarray(lg["delta_sent"]))
    straight = np.abs(FF.curvature(P))[idx] < 0.3
    dist = float(np.sum(np.abs(np.diff(s))))
    return dict(spec=list(spec), seed=seed, rms_straight=float(np.sqrt(np.mean(d[straight] ** 2))),
                tv_per_m=float(np.sum(np.abs(np.diff(d))) / dist))


def weave(procs=None):
    """RMS delta di bagian lurus (|kappa| < 0.3 1/m) dan total variasi delta per meter, 10 seed noise."""
    with F._pool(procs) as p:
        rows = p.map(_weave_job, [(sp, s) for sp in WEAVE_SPECS for s in F.NOISE_SEEDS], chunksize=2)
    res = {}
    for sp in WEAVE_SPECS:
        rr = [r for r in rows if r["spec"] == list(sp)]
        res[f"{sp[0]}:{sp[1]}"] = {k: (float(np.mean([r[k] for r in rr])), float(np.std([r[k] for r in rr])))
                                   for k in ("rms_straight", "tv_per_m")}
    json.dump(res, open(f"{OUT}/ayunan_setir.json", "w"), indent=1)
    for k, v in res.items():
        print(f"  {k:48s} RMS δ lurus {v['rms_straight'][0]:5.2f} ± {v['rms_straight'][1]:.2f}°   "
              f"TV δ {v['tv_per_m'][0]:6.1f} ± {v['tv_per_m'][1]:.1f} °/m")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["anim", "fov", "figs", "weave", "all"])
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.what in ("figs", "all"):
        figs()
    if a.what in ("anim", "all"):
        anim()
    if a.what in ("fov", "all"):
        fov()
    if a.what in ("weave", "all"):
        weave()


if __name__ == "__main__":
    main()

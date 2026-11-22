"""Ablation v3 (preset toy): Stanley vs varian PPO-Lagrangian di path uji.

  python compare_v3.py --out results/toy_v3

Untuk setiap kontroler dan setiap kondisi v in {0.42, 0.6, 0.84} x noise {0,1} x blind {0,1}:
  RMS CTE total / dekat tikungan tajam / bagian lain, RMS psi, max |alpha|, langkah pelanggaran FOV,
  RMS delta-delta per langkah, selesai/gagal.
"Dekat tikungan tajam" = posisi kendaraan dalam radius 0.3 m dari titik path dengan R_path < R_krit, dengan
R_krit = rho/(2 sin alpha_bar) dari kendaraan BASE (rho = 0.35 -> 0.340 m) untuk SEMUA varian, supaya bagian
path yang dihitung sama (varian F memakai rho = 0.25, R_krit-nya sendiri 0.243 m).
Env tiap policy dibangun dari cfg_overrides checkpoint (obs_version, err_norm, rho, ...), dengan
terminate_on_fov_loss = False. Stanley memakai parameter fisik yang sama (rho) dengan observasi default.
"""
import argparse
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import toy_config
from controllers import RLPolicy, Stanley, run_episode
from evaluate import eval_cfg, path_radius
from fov_env import FovPathEnv

# (label, checkpoint atau None untuk Stanley, ke Stanley, rho Stanley, warna, bagian dari rantai ablation?)
VARIANTS = [
    ("Stanley (rho=0.35, ke=3)", None, 3.0, None, "#1f6fd1", True),
    ("Stanley (rho=0.25)", None, "results/toy_v3/stanley_rho025/stanley_tuning.json", 0.25, "#6fa8e8", True),
    ("base", "runs/toy/best.pt", None, None, "#7f7f7f", True),
    ("C", "runs/toy_v3_C/best.pt", None, None, "#e08a1e", True),
    ("C+D", "runs/toy_v3_CD/best.pt", None, None, "#c9b11a", True),
    ("C+D+E", "runs/toy_v3_CDE/best.pt", None, None, "#2a9d4b", True),
    ("C+D+E+B", "runs/toy_v3_CDEB/best.pt", None, None, "#d6372b", True),
    ("C+D+E+B+F", "runs/toy_v3_CDEBF/best.pt", None, None, "#8e44ad", True),
    ("C+D (w=0.5)", "runs/toy_v3_CD_w05/best.pt", None, None, "#b07a4f", False),
    ("C+D+E+B (w=0.5)", "runs/toy_v3_CDEB_w05/best.pt", None, None, "#e377c2", False),
    # penyesuaian kehalusan steering (RMS Δδ dengan noise > 1.5 deg pada w_dact = 3)
    ("C+D+E+B (w_dact=6)", "runs/toy_v3_CDEB_wd6/best.pt", None, None, "#ff7f50", False),
    ("C+D+E+B (w_dact=10)", "runs/toy_v3_CDEB_wd10/best.pt", None, None, "#8b0000", False),
    ("C+D+E+B+F (w_dact=6)", "runs/toy_v3_CDEBF_wd6/best.pt", None, None, "#c39bd3", False),
    ("C+D+E+B+F (w_dact=10)", "runs/toy_v3_CDEBF_wd10/best.pt", None, None, "#4a235a", False),
]
SPEEDS = [0.42, 0.6, 0.84]
COND = [(n, b) for b in (False, True) for n in (False, True)]          # (noise, blind)
NEAR_R = 0.3                                                         # [m]


def sharp_points(path, r_krit):
    return path.xy[path_radius(path) < r_krit]


def metrics(lg, amax, sharp_xy):
    rms = lambda x: float(np.sqrt(np.mean(x ** 2))) if len(x) else float("nan")
    xy = np.c_[lg["x"], lg["y"]]
    if len(sharp_xy):
        d = np.sqrt(((xy[:, None, :] - sharp_xy[None, :, :]) ** 2).sum(-1)).min(1)
        near = d <= NEAR_R
    else:
        near = np.zeros(len(xy), bool)
    a = np.abs(lg["alpha"])
    return dict(rms_ct_cm=100 * rms(lg["ct"]), rms_ct_sharp_cm=100 * rms(lg["ct"][near]),
                rms_ct_other_cm=100 * rms(lg["ct"][~near]), frac_sharp=float(near.mean()),
                rms_psi_deg=float(np.rad2deg(rms(lg["psi"]))), max_alpha_deg=float(np.rad2deg(a.max())),
                fov_viol=int((a >= amax).sum()),
                rms_ddelta_deg=float(np.rad2deg(rms(np.diff(lg["delta"])))),
                max_abs_delta_deg=float(np.rad2deg(np.abs(lg["delta"]).max())),
                reached=bool(lg["reached"]), time_s=float(lg["t"][-1]))


def load_ctrl(label, ck, ke, rho):
    if ck is None:
        if isinstance(ke, str):                               # hasil tune_stanley.py
            ke = float(json.load(open(ke))["ke_best"])
        over = {} if rho is None else {"rho": rho}
        return Stanley(ke), over, f"ke={ke:g}"
    rl = RLPolicy(ck)
    return rl, rl.cfg_overrides, f"obs_v{rl.obs_version}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/toy_v3")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    base = toy_config()
    amax = base.vehicle.alpha_max
    r_krit = base.vehicle.rho / (2 * np.sin(amax))
    env0 = FovPathEnv(eval_cfg("toy", False), eval_mode=True); env0.reset(seed=0)
    sharp_xy = sharp_points(env0.path, r_krit)

    ctrls = []
    for label, ck, ke, rho, col, chain in VARIANTS:
        if ck is not None and not os.path.exists(ck):
            print(f"[lewati] {label}: {ck} tidak ada"); continue
        if isinstance(ke, str) and not os.path.exists(ke):
            print(f"[lewati] {label}: {ke} tidak ada"); continue
        c, over, info = load_ctrl(label, ck, ke, rho)
        ctrls.append((label, c, over, col, chain, info))

    rows, logs = [], {}
    for label, c, over, col, chain, info in ctrls:
        for noise, blind in COND:
            cfg = eval_cfg("toy", noise, blind, over)
            for v in SPEEDS:
                lg = run_episode(FovPathEnv(cfg, eval_mode=True, v_override=v), c, seed=0)
                m = metrics(lg, amax, sharp_xy)
                rows.append(dict(variant=label, info=info, v=v, noise=noise, blind=blind, **m))
                if v == 0.6:
                    logs[(label, noise, blind)] = lg
        print(f"selesai: {label} ({info})", flush=True)

    # ---------------- CSV (format panjang)
    keys = list(rows[0].keys())
    with open(f"{a.out}/ablation_v3.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    json.dump(dict(r_krit=r_krit, near_radius=NEAR_R, rows=rows), open(f"{a.out}/ablation_v3.json", "w"), indent=1)

    # ---------------- Markdown
    get = lambda lab, v, n, b: next(r for r in rows if r["variant"] == lab and r["v"] == v and r["noise"] == n and r["blind"] == b)
    labels = [c[0] for c in ctrls]
    md = [f"# Ablation v3 (preset toy, path uji)\n",
          f"R_krit = {r_krit:.3f} m (base), \"dekat tikungan tajam\" = dalam {NEAR_R} m dari titik path dengan R < R_krit.\n"]
    hdr = "| Varian | CTE (cm) | CTE tajam | CTE lain | ψ (°) | max\\|α\\| (°) | Langgar FOV | Δδ (°/langkah) | max\\|δ\\| (°) | Selesai |"
    sep = "|" + "---|" * 10
    for n, b in COND:
        md += [f"\n## v = 0.6 m/s, noise = {'ya' if n else 'tidak'}, blind = {'ya' if b else 'tidak'}\n", hdr, sep]
        for lab in labels:
            r = get(lab, 0.6, n, b)
            md.append(f"| {lab} | {r['rms_ct_cm']:.2f} | {r['rms_ct_sharp_cm']:.2f} | {r['rms_ct_other_cm']:.2f} | "
                      f"{r['rms_psi_deg']:.2f} | {r['max_alpha_deg']:.1f} | {r['fov_viol']} | {r['rms_ddelta_deg']:.2f} | "
                      f"{r['max_abs_delta_deg']:.1f} | {'ya' if r['reached'] else '**gagal**'} |")
    md += ["\n## Robustness kecepatan (noise = ya): CTE lain (cm) / langgar FOV / selesai\n",
           "| Varian | " + " | ".join(f"v={v} blind=tidak | v={v} blind=ya" for v in SPEEDS) + " |",
           "|---|" + "---|" * (2 * len(SPEEDS))]
    for lab in labels:
        cells = []
        for v in SPEEDS:
            for b in (False, True):
                r = get(lab, v, True, b)
                cells.append(f"{r['rms_ct_other_cm']:.2f} / {r['fov_viol']} / {'✓' if r['reached'] else '✗'}")
        md.append(f"| {lab} | " + " | ".join(cells) + " |")
    open(f"{a.out}/ablation_v3.md", "w", encoding="utf-8").write("\n".join(md) + "\n")

    # ---------------- plot time series di path uji (v = 0.6, tanpa noise)
    for b in (False, True):
        fig, axs = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
        for label, c, over, col, chain, info in ctrls:
            if not chain:
                continue
            lg = logs[(label, False, b)]
            ls = "--" if label.startswith("Stanley") else "-"
            axs[0].plot(lg["t"], 100 * lg["ct"], color=col, ls=ls, lw=1.3, label=label)
            axs[1].plot(lg["t"], np.rad2deg(lg["alpha"]), color=col, ls=ls, lw=1.3)
            axs[2].plot(lg["t"], np.rad2deg(lg["delta"]), color=col, ls=ls, lw=1.3)
        for s in (1, -1):
            axs[1].axhline(s * np.rad2deg(amax), color="k", ls="--", lw=1)
            axs[2].axhline(s * np.rad2deg(base.vehicle.delta_max), color="k", ls=":", lw=1)
        axs[0].set_ylabel("CTE (cm)"); axs[1].set_ylabel("α (deg)"); axs[2].set_ylabel("δ (deg)")
        axs[2].set_xlabel("Waktu (s)")
        axs[0].set_title(f"Path uji, v = 0.6 m/s, tanpa noise, blind = {'ya' if b else 'tidak'}")
        axs[0].legend(fontsize=7.5, ncol=2)
        for ax in axs:
            ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(f"{a.out}/timeseries_{'blind' if b else 'normal'}.png", dpi=140); plt.close(fig)

    # ---------------- bar chart metrik per varian (v = 0.6, blind = tidak; noise = tidak & ya)
    mets = [("rms_ct_cm", "RMS CTE (cm)"), ("rms_ct_sharp_cm", "CTE tikungan tajam (cm)"),
            ("rms_ct_other_cm", "CTE bagian lain (cm)"), ("rms_psi_deg", "RMS ψ (deg)"),
            ("max_alpha_deg", "max |α| (deg)"), ("rms_ddelta_deg", "RMS Δδ (deg/langkah)")]
    fig, axs = plt.subplots(2, 3, figsize=(16, 8))
    x = np.arange(len(labels)); wdt = 0.4
    for ax, (k, t) in zip(axs.ravel(), mets):
        for j, n in enumerate((False, True)):
            vals = [get(lab, 0.6, n, False)[k] for lab in labels]
            ax.bar(x + (j - 0.5) * wdt, vals, wdt, color=[c[3] for c in ctrls], alpha=0.55 if not n else 1.0,
                   edgecolor="k", lw=0.5, label="tanpa noise" if not n else "dengan noise")
        ax.set_xticks(x); ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=8)
        ax.set_title(t); ax.grid(alpha=0.3, axis="y")
    axs[0, 0].legend(fontsize=8)
    axs[1, 1].axhline(np.rad2deg(amax), color="k", ls="--", lw=1)
    axs[1, 2].axhline(1.5, color="k", ls="--", lw=1)
    fig.suptitle("Ablation v3: v = 0.6 m/s, blind = tidak (batang pudar = tanpa noise, pekat = dengan noise)")
    fig.tight_layout(); fig.savefig(f"{a.out}/bars_v3.png", dpi=140); plt.close(fig)
    print("\n".join(md))


if __name__ == "__main__":
    main()

"""Daftar semua folder runs/ beserta perintah pelatihan persis untuk membuatnya ulang -> docs/daftar_run.md.

Perintah disusun dari argumen yang tersimpan di checkpoint (kunci 'args'): hanya argumen yang berbeda dari default
ppo_lagrangian.py yang ditulis. Hasil pelatihan ulang bisa berbeda sedikit dari checkpoint asli (urutan float di CPU,
versi PyTorch), tetapi distribusi, reward, cost, dan hiperparameter sama.

  python tools/daftar_run.py
"""
import argparse
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)


class _Got(Exception):
    pass


def parser():
    """Ambil parser ppo_lagrangian.main() tanpa menjalankan training."""
    import ppo_lagrangian
    box = {}
    orig = argparse.ArgumentParser.parse_args

    def grab(self, *a, **k):
        box["p"] = self
        raise _Got
    argparse.ArgumentParser.parse_args = grab
    try:
        ppo_lagrangian.main()
    except _Got:
        pass
    finally:
        argparse.ArgumentParser.parse_args = orig
    return box["p"]


def _norm(v):
    """Skalar lama (mis. caps_sigma 0.05) = list satu elemen [0.05] di kode sekarang (perilaku sama)."""
    if isinstance(v, (list, tuple)):
        return list(v) if len(v) != 1 else v[0]
    return v


def command(p, args):
    out = ["python ppo_lagrangian.py"]
    for act in p._actions:
        d = act.dest
        if d == "help" or d not in args or not act.option_strings:
            continue
        v, flag = args[d], act.option_strings[-1]
        if isinstance(act, argparse._StoreTrueAction):
            if v:
                out.append(flag)
        elif v is not None and _norm(v) != _norm(act.default):
            out.append(f"{flag} {' '.join(map(str, v)) if isinstance(v, (list, tuple)) else v}")
    if args.get("out") and "--out" not in " ".join(out):
        out.append(f"--out {args['out']}")
    return " ".join(out)


EARLY = """## Hasil tahap awal (tidak dipakai laporan)

Folder hasil berikut berasal dari tahap awal proyek dan tidak dipakai laporan, sehingga tidak ada lagi di branch `main`.
Tahap awal itu adalah preset `paper` (path skala paper) dan preset `toy` (mobil mainan dengan parameter tebakan, sebelum
simulator dikalibrasi ke mobil nyata). Folder-folder ini masih tersedia di riwayat git, di tag `laporan-v1`, dan bisa
dibuat ulang dengan perintah di `docs/catatan_pengembangan.md`. Run pelatihan pembuatnya (`paper*`, `toy*`) tercantum di
tabel di bawah.

| Folder | Isi |
|---|---|
| `results/paper`, `results/paper_noise` (+ `*_backup_20261121`) | Evaluasi preset `paper` (`evaluate.py`, `animate.py`, `analysis_steady_state.py`) |
| `results/toy`, `results/toy_check` | Evaluasi awal preset `toy` |
| `results/toy_v2` | Evaluasi per run preset `toy` reward v2 (`toy`, `toy_B`, `toy_BC_*`, ..., dari `evaluate.py`) |
| `results/toy_v3` | Ablasi v3: error absolut, antisipasi kelengkungan, ρ kecil (`compare_v3.py`, `tune_stanley.py`) |

Hasil yang dipakai laporan ada di `results/car/`, dan gambar laporan di `results/car/final_sim_rl/`.

## Preset car_n4 (tidak dipakai laporan)

Preset car_n4 dan tests/test_car_n4.py adalah implementasi awal saran perbaikan desain reward (bonus per langkah dan
penalti gagal sebanding sisa lintasan; laporan Bab 6, saran 3). Pelatihannya belum selesai dan tidak dipakai di laporan.

## Run pelatihan

"""


def size(d):
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(d) for f in fs)


def main():
    p = parser()
    rows = []
    for name in sorted(os.listdir("runs")):
        d = f"runs/{name}"
        if not os.path.isdir(d):
            continue
        ck = next((f"{d}/{f}" for f in ("val_best.pt", "best.pt", "last.pt") if os.path.exists(f"{d}/{f}")), None)
        if ck is None:
            rows.append((name, size(d), "-", "(tanpa checkpoint)"))
            continue
        c = torch.load(ck, map_location="cpu", weights_only=False)
        a = c.get("args") or {}
        rows.append((name, size(d), a.get("preset", c.get("preset", "?")), command(p, a) if a else "(args tidak tersimpan)"))
    kept = ("car_opt2_t05s05_s5", "car_opt_a_s2", "car_n3_cs1_wd200_s1")
    with open("docs/daftar_run.md", "w", encoding="utf-8") as f:
        f.write("# Daftar run pelatihan (`runs/`)\n\n"
                "Dibuat oleh `python tools/daftar_run.py`. Hanya run yang ditandai **di git** yang di-commit di branch\n"
                "utama: model laporan CAPS s5, pembanding ablasi opt_a s2, dan satu run yang dipakai uji regresi.\n"
                "Folder lain bisa dibuat ulang dengan perintah di tabel. Folder itu juga masih ada di riwayat git,\n"
                "sebelum tag `laporan-v1`.\n\n"
                f"Total {len(rows)} folder, {sum(r[1] for r in rows) / 1e6:.0f} MB.\n\n"
                + EARLY +
                "| Run | Ukuran | Preset | Perintah pelatihan |\n|---|---|---|---|\n")
        for n, s, pr, cmd in rows:
            tag = f"**{n}** (di git)" if n in kept else n
            f.write(f"| {tag} | {s / 1e6:.1f} MB | {pr} | `{cmd}` |\n")
    print(f"docs/daftar_run.md: {len(rows)} run")
    for n, s, pr, cmd in rows:
        if n in kept:
            print(n, "->", cmd)


if __name__ == "__main__":
    main()

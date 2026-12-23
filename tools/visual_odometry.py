"""Visual odometry dari video run Pi: kecepatan & laju yaw nyata dari perpindahan stiker di BEV.

  python tools/visual_odometry.py                                   # run default di data/real
  python tools/visual_odometry.py --run-dir path/ke/runs/<folder>   # run lain (butuh video.mp4 + log.csv)
       [--calib-dir path/ke/calib] [--config path/ke/config_used.yaml] [--out results/car/vo]

Cara kerja (per frame k):
  1. panel kiri video (640x360 = kamera mentah) di-remap ke BEV persis seperti BEVCalibrator di Pi;
  2. stiker kuning diekstrak dengan pipeline HSV LaneDetector (config run); stiker yang menyentuh tepi
     area BEV valid dibuang (pusatnya bias karena terpotong);
  3. setiap stiker dilacak (ID) dari frame ke frame: tetangga terdekat setelah prediksi gerak, maks 1.5 cm
     (periode stiker 8.5 cm >> gerak per frame ~0.4 cm sehingga tidak ambigu);
  4. gerak ego antara frame k-N dan k (default N = 15, ~5 cm) = transformasi kaku 2D terbaik (Kabsch,
     robust) dari stiker yang sama di kedua frame: p_k = R(-dth) (p_{k-N} - T).
Lag N > 1 penting: pusat stiker "melompat" beberapa mm antar frame (teks hitam memecah masker, blur),
sebanding dengan gerak per frame (~4 mm), sehingga estimasi frame-ke-frame sangat berisik dan bias.
Kecepatan pada tengah jendela = |T| / (t_k - t_{k-N}); jarak tempuh = integral kecepatan.
Satu frame video = satu baris log (README_DATA). Keluaran: vo.csv + vo.png di --out.
Catatan: skala mengikuti BEV (kalibrasi AprilTag, RMS 2 mm) dan mengasumsikan lantai datar.
"""
import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from car_model import CarCamera, load_run_config, run_dir  # noqa: E402


def rigid_2d(P, Q):
    """Kabsch 2D: cari R, t sehingga Q ~ R P + t. Return (theta, t)."""
    pc, qc = P.mean(0), Q.mean(0)
    Hm = (P - pc).T @ (Q - qc)
    th = np.arctan2(Hm[0, 1] - Hm[1, 0], Hm[0, 0] + Hm[1, 1])
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return th, qc - R @ pc


def match(prev, cur, shift, gate):
    """Pasangan (i, j) tetangga terdekat timbal balik antara prev - shift dan cur, jarak < gate."""
    if len(prev) == 0 or len(cur) == 0:
        return []
    D = np.linalg.norm((prev - shift)[:, None, :] - cur[None, :, :], axis=2)
    out = []
    for i in range(len(prev)):
        j = int(np.argmin(D[i]))
        if D[i, j] < gate and int(np.argmin(D[:, j])) == i:
            out.append((i, j))
    return out


def track_dashes(frames_pts, gate=0.015):
    """Lacak stiker antar frame. frames_pts: list array [n_k, 2]. Return list dict {id: p} per frame."""
    out, prev_ids, prev_pts, nid = [], [], np.zeros((0, 2)), 0
    step = np.zeros(2)                                    # perpindahan titik lantai per frame (vehicle frame)
    for P in frames_pts:
        pairs = match(prev_pts, P, -step, gate)
        if len(pairs) < 2:                                # coba tanpa prediksi (mis. setelah berhenti)
            pairs = match(prev_pts, P, np.zeros(2), gate) if len(pairs) < 1 else pairs
        ids = [None] * len(P)
        for i, j in pairs:
            ids[j] = prev_ids[i]
        if pairs:
            d = np.array([P[j] - prev_pts[i] for i, j in pairs])
            step = 0.7 * step + 0.3 * np.median(d, axis=0)
        for j in range(len(P)):
            if ids[j] is None:
                ids[j], nid = nid, nid + 1
        out.append(dict(zip(ids, P)))
        prev_ids, prev_pts = ids, P
    return out


def ego_motion(prev, cur, pred=None, gate=0.02, min_x_spread=0.12, pairs=None):
    """Gerak ego dari pasangan titik (vehicle frame). prev, cur: [N,2]. pred: (dx, dy, dth) tebakan.
    pairs: pasangan indeks yang sudah diketahui (mis. dari ID lacak). Return (dx, dy, dth, n_match) atau None."""
    if len(prev) == 0 or len(cur) == 0:
        return None
    if pairs is None:
        dx, dy, dth = pred if pred is not None else (0.0, 0.0, 0.0)
        c, s = np.cos(-dth), np.sin(-dth)
        Rm = np.array([[c, -s], [s, c]])
        guess = (prev - [dx, dy]) @ Rm.T                  # posisi prediksi titik prev di frame k
        D = np.linalg.norm(guess[:, None, :] - cur[None, :, :], axis=2)
        pairs = []
        for i in range(len(prev)):
            j = int(np.argmin(D[i]))
            if D[i, j] < gate and int(np.argmin(D[:, j])) == i:
                pairs.append((i, j))
    if not pairs:
        return None
    P = prev[[i for i, _ in pairs]]
    Q = cur[[j for _, j in pairs]]
    for _ in range(3):                                    # buang pasangan outlier (> 4 mm dari model)
        if len(P) >= 2 and np.ptp(P[:, 0]) >= min_x_spread:
            th, t = rigid_2d(P, Q)                        # Q = R(th) P + t  ;  p_k = R(-dth)(p_{k-1} - T)
        else:                                             # titik terlalu sedikit/berdekatan: translasi saja
            th, t = 0.0, np.median(Q - P, axis=0)
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        res = np.linalg.norm(P @ R.T + t - Q, axis=1)
        keep = res < max(0.004, 2.5 * np.median(res))
        if keep.all() or keep.sum() < 2:
            break
        P, Q = P[keep], Q[keep]
    dth_e = -th
    T = -np.linalg.solve(R, t)                            # R(th)(p - T) = R p + t  ->  T = -R^-1 t
    return float(T[0]), float(T[1]), float(dth_e), len(P)


def smooth(x, win):
    from scipy.signal import savgol_filter
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(x)
    if ok.sum() < win + 2:
        return x
    xi = np.interp(np.arange(len(x)), np.flatnonzero(ok), x[ok])
    return savgol_filter(xi, win, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=None, help="folder run (video.mp4 + log.csv); default run data/real")
    ap.add_argument("--calib-dir", default=None, help="folder calib (bev.yaml + camera_calib.yaml)")
    ap.add_argument("--config", default=None, help="config_used.yaml (default: di folder run)")
    ap.add_argument("--lag", type=int, default=15, help="jarak frame N untuk estimasi gerak (default 15 = 0.5 s)")
    ap.add_argument("--smooth-frames", type=int, default=9)
    ap.add_argument("--x-max", type=float, default=0.65,
                    help="hanya stiker dengan X <= ini [m]: di luar daerah tag kalibrasi skala BEV memampat "
                         "(run identifikasi: jarak stiker 8.3 cm di X 0.25-0.65, ~7 cm di X > 0.65)")
    ap.add_argument("--out", default="results/car/vo")
    a = ap.parse_args()
    rd = a.run_dir or run_dir()
    import cv2
    import yaml
    cfg = yaml.safe_load(open(a.config or os.path.join(rd, "config_used.yaml"))) if (a.config or os.path.exists(
        os.path.join(rd, "config_used.yaml"))) else load_run_config()
    cam = CarCamera(a.calib_dir, cfg)
    with open(os.path.join(rd, "log.csv")) as f:
        rows = list(csv.DictReader(f))
    t_log = np.array([float(r["t"]) for r in rows])
    armed = np.array([float(r["armed"]) for r in rows]) > 0

    cap = cv2.VideoCapture(os.path.join(rd, "video.mp4"))
    pts = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        bev = cam.warp(fr[:, :cam.img_w])
        dashes = [d for d in cam.detect_dashes(bev) if not d["cut"] and d["p"][0] <= a.x_max]
        pts.append(np.array([d["p"] for d in dashes]).reshape(-1, 2))
    cap.release()
    n = min(len(pts), len(t_log))
    t = t_log[:n]
    tracks = track_dashes(pts[:n])
    N = a.lag
    # gerak antara k-N dan k, ditempatkan di tengah jendela; dibagi rata ke N langkah
    dxk, dyk, dthk = (np.full(n, np.nan) for _ in range(3))
    nmatch = np.zeros(n, dtype=int)
    v_raw = np.full(n, np.nan)
    yaw_raw = np.full(n, np.nan)
    for k in range(N, n):
        a_, b_ = tracks[k - N], tracks[k]
        common = sorted(set(a_) & set(b_))
        if not common:
            continue
        P = np.array([a_[i] for i in common])
        Q = np.array([b_[i] for i in common])
        m = ego_motion(P, Q, pairs=[(i, i) for i in range(len(common))])
        if m is None:
            continue
        c = k - N // 2
        T = t[k] - t[k - N]
        v_raw[c] = np.hypot(m[0], m[1]) * np.sign(m[0]) / T
        yaw_raw[c] = m[2] / T
        dxk[c], dyk[c], dthk[c] = m[0] / N, m[1] / N, m[2] / N
        nmatch[c] = m[3]
    v = smooth(v_raw, a.smooth_frames)
    yaw = smooth(yaw_raw, a.smooth_frames)
    est = np.flatnonzero(np.isfinite(v_raw))
    if est.size:                                          # di luar rentang estimasi: tidak diketahui (bukan ekstrapolasi)
        outside = (np.arange(n) < est[0]) | (np.arange(n) > est[-1])
        v[outside] = np.nan
        yaw[outside] = np.nan
    dt = np.diff(t, prepend=t[0])
    dt[0] = np.median(np.diff(t))
    s = np.cumsum(np.nan_to_num(v) * dt)
    R = np.c_[np.arange(n), dxk, dyk, dthk, nmatch, [len(p) for p in pts[:n]]]

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "vo.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "t", "armed", "n_dash", "n_match", "dx_m", "dy_m", "dth_rad", "v_raw_mps", "v_mps",
                    "yaw_rate_rad_s", "s_m"])
        for i in range(n):
            w.writerow([i, round(t[i], 4), int(armed[i]), int(R[i, 5]), int(R[i, 4])] +
                       [("" if not np.isfinite(x) else round(float(x), 6)) for x in
                        (dxk[i], dyk[i], dthk[i], v_raw[i], v[i], yaw[i], s[i])])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t0 = t[np.flatnonzero(armed[:n])[0]] if armed[:n].any() else 0.0
    fig, ax = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    ax[0].plot(t - t0, v_raw, ".", ms=2, alpha=0.4, label="per frame")
    ax[0].plot(t - t0, v, lw=1.5, label=f"Savitzky-Golay {a.smooth_frames} frame")
    ax[0].set_ylabel("v [m/s]"); ax[0].legend(); ax[0].set_ylim(-0.02, 0.3)
    ax[1].plot(t - t0, np.degrees(yaw)); ax[1].set_ylabel("yaw rate [deg/s]")
    ax[2].plot(t - t0, s); ax[2].set_ylabel("jarak tempuh [m]"); ax[2].set_xlabel("t sejak armed [s]")
    for x in ax:
        x.grid(alpha=0.3)
    fig.suptitle("Visual odometry: " + os.path.basename(rd.rstrip("/\\")))
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "vo.png"), dpi=120)
    mv = armed[:n] & (np.nan_to_num(v) > 0.02)
    print(f"frame {n}, estimasi gerak (lag {N}) di {np.isfinite(v_raw).mean()*100:.1f}% frame, "
          f"rentang frame {est[0] if est.size else '-'}..{est[-1] if est.size else '-'}")
    if mv.any():
        print(f"bergerak {mv.sum()} frame: v median {np.median(v[mv]):.3f} m/s, rata-rata {np.mean(v[mv]):.3f} m/s; "
              f"jarak dalam rentang estimasi {s[-1]:.3f} m (skala BEV; periode stiker di BEV ~8.3 cm vs 8.54 cm)")
    print("->", os.path.join(a.out, "vo.csv"))


if __name__ == "__main__":
    main()

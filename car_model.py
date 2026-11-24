"""Model kamera + lantai mobil asli (dari data/real/calib) dan utilitas data run.

Isi:
  data_dir()            lokasi folder data mobil asli (data/real atau data_real/data/real)
  CarCamera             proyeksi lantai -> piksel (K, D, H dari bev.yaml), peta remap BEV,
                        tabel visibilitas visible(X, Y), dan ekstraksi stiker kuning (HSV) dari BEV
  load_run_log()        baca log.csv run Pi sebagai dict numpy
  load_track()          waypoint lintasan nyata -> RefPath halus (spline) + perpanjangan lurus di belakang

Konvensi (sama dengan kode Pi): X maju, Y kiri, origin = tengah poros depan (titik referensi BEV).
Peta remap dibangun persis seperti pi_code/bev_calibrator.BEVCalibrator._build_maps.
"""
import csv
import math
import os

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.abspath(__file__))
_DATA_CANDIDATES = ("data/real", "data_real/data/real")
RUN_ID = "run_20261121_194506"


def data_dir():
    """Folder data mobil asli. Override dengan env FOV_REAL_DATA."""
    env = os.environ.get("FOV_REAL_DATA")
    if env:
        return env
    for c in _DATA_CANDIDATES:
        p = os.path.join(ROOT, c)
        if os.path.isfile(os.path.join(p, "README_DATA.md")):
            return p
    raise FileNotFoundError("Data mobil asli tidak ditemukan di " + " / ".join(_DATA_CANDIDATES))


def run_dir(run=RUN_ID):
    return os.path.join(data_dir(), run)


def load_run_config(run=RUN_ID):
    with open(os.path.join(run_dir(run), "config_used.yaml")) as f:
        return yaml.safe_load(f)


def load_run_log(run=RUN_ID):
    with open(os.path.join(run_dir(run), "log.csv")) as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) if r[k] != "" else np.nan for r in rows]) for k in rows[0]}


# ----------------------------------------------------------------------------- kamera
def _distort(xn, yn, D):
    """Model distorsi OpenCV (k1, k2, p1, p2, k3) pada koordinat ternormalisasi."""
    k1, k2, p1, p2, k3 = (list(D) + [0] * 5)[:5]
    r2 = xn * xn + yn * yn
    rad = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
    xd = xn * rad + 2 * p1 * xn * yn + p2 * (r2 + 2 * xn * xn)
    yd = yn * rad + p1 * (r2 + 2 * yn * yn) + 2 * p2 * xn * yn
    return xd, yd


class CarCamera:
    """Geometri kamera mobil: lantai (X, Y) -> piksel gambar mentah, dan crop BEV."""

    def __init__(self, calib_dir=None, cfg=None):
        calib_dir = calib_dir or os.path.join(data_dir(), "calib")
        b = yaml.safe_load(open(os.path.join(calib_dir, "bev.yaml")))
        c = yaml.safe_load(open(os.path.join(calib_dir, "camera_calib.yaml")))
        self.cfg = cfg if cfg is not None else load_run_config()
        self.H = np.array(b["H"], dtype=np.float64)          # piksel tanpa distorsi -> piksel BEV
        self.Hinv = np.linalg.inv(self.H)
        self.K = np.array(c["K"], dtype=np.float64)
        self.Kinv = np.linalg.inv(self.K)
        self.D = np.array(c["D"], dtype=np.float64).ravel()
        self.img_w, self.img_h = int(b["img_w"]), int(b["img_h"])
        self.ppm = float(b["ppm"])
        self.bev_w, self.bev_h = int(b["bev_w"]), int(b["bev_h"])
        self.cx, self.cy = map(float, b["cam_center"])
        self.x_min, self.x_max = float(b["x_min_m"]), float(b["x_max_m"])
        self.y_half = float(b["y_half_width_m"])
        self._vis = None
        self._maps = None

    # --- koordinat BEV (sama dengan BEVCalibrator)
    def world_to_bev(self, X, Y):
        return self.cx - np.asarray(Y) * self.ppm, self.cy - np.asarray(X) * self.ppm

    def bev_to_world(self, u, v):
        return (self.cy - np.asarray(v)) / self.ppm, (self.cx - np.asarray(u)) / self.ppm

    @property
    def r_fold(self):
        """Radius ternormalisasi (tanpa distorsi) tempat polinomial distorsi berhenti monoton.
        Titik dengan r >= r_fold "terlipat" kembali ke dalam gambar padahal sebenarnya di luar bingkai."""
        if not hasattr(self, "_r_fold"):
            k1, k2, p1, p2, k3 = (list(self.D) + [0] * 5)[:5]
            r = np.linspace(0, 3, 30001)
            drd = 1 + 3 * k1 * r ** 2 + 5 * k2 * r ** 4 + 7 * k3 * r ** 6
            bad = np.flatnonzero(drd <= 0)
            self._r_fold = float(r[bad[0]]) if bad.size else np.inf
        return self._r_fold

    def bev_to_image(self, u, v):
        """Piksel BEV -> piksel gambar mentah (berdistorsi). Return (x, y, valid).
        valid = di depan kamera dan di dalam daerah monoton model distorsi (r < r_fold)."""
        u = np.asarray(u, dtype=np.float64)
        v = np.asarray(v, dtype=np.float64)
        p = self.Hinv @ np.vstack([u.ravel(), v.ravel(), np.ones(u.size)])
        w = p[2]
        ok = w > 1e-9
        und = p[:2] / np.where(ok, w, 1.0)
        n = self.Kinv @ np.vstack([und, np.ones(u.size)])
        xn, yn = n[0] / n[2], n[1] / n[2]
        ok &= np.hypot(xn, yn) < self.r_fold
        xd, yd = _distort(xn, yn, self.D)
        x = self.K[0, 0] * xd + self.K[0, 2]
        y = self.K[1, 1] * yd + self.K[1, 2]
        return x.reshape(u.shape), y.reshape(u.shape), ok.reshape(u.shape)

    def world_to_image(self, X, Y):
        return self.bev_to_image(*self.world_to_bev(X, Y))

    def visible_exact(self, X, Y, crop=True):
        """Titik lantai terlihat: proyeksi di dalam gambar 640x360 (dan di dalam crop BEV bila crop=True)."""
        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64)
        x, y, ok = self.world_to_image(X, Y)
        ok = ok & (x >= 0) & (x <= self.img_w - 1) & (y >= 0) & (y <= self.img_h - 1)
        if crop:
            ok &= (X >= self.x_min) & (X <= self.x_max) & (np.abs(Y) <= self.y_half)
        return ok

    # --- tabel visibilitas (cepat, dipakai simulator)
    def _build_vis(self, res=0.0025):
        self._res = res
        self._gx = np.arange(self.x_min, self.x_max + res / 2, res)
        self._gy = np.arange(-self.y_half, self.y_half + res / 2, res)
        XX, YY = np.meshgrid(self._gx, self._gy, indexing="ij")
        self._vis = self.visible_exact(XX, YY, crop=True)

    def visible(self, X, Y):
        """visible(X, Y) dari tabel (resolusi 2.5 mm). Titik di luar crop BEV -> False."""
        if self._vis is None:
            self._build_vis()
        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64)
        i = np.rint((X - self.x_min) / self._res).astype(np.int64)
        j = np.rint((Y + self.y_half) / self._res).astype(np.int64)
        inside = (i >= 0) & (i < self._vis.shape[0]) & (j >= 0) & (j < self._vis.shape[1])
        out = np.zeros(np.broadcast(X, Y).shape, dtype=bool)
        out[inside] = self._vis[i[inside], j[inside]]
        return out

    def alpha_limits_deg(self, rho, crop=True):
        """Rentang sudut alpha (titik lantai pada jarak rho dari origin) yang terlihat."""
        a = np.radians(np.linspace(-89, 89, 3561))
        ok = self.visible_exact(rho * np.cos(a), rho * np.sin(a), crop=crop)
        return float(np.degrees(a[ok].min())), float(np.degrees(a[ok].max()))

    # --- remap BEV (persis BEVCalibrator._build_maps)
    def bev_maps(self):
        if self._maps is None:
            import cv2
            u, v = np.meshgrid(np.arange(self.bev_w, dtype=np.float64), np.arange(self.bev_h, dtype=np.float64))
            pts = np.stack([u.ravel(), v.ravel(), np.ones(u.size)], axis=0)
            und = self.Hinv @ pts
            w = und[2]
            valid = w > 1e-9
            und_xy = und[:2] / np.where(valid, w, 1.0)
            m = 0.15
            valid &= (und_xy[0] > -m * self.img_w) & (und_xy[0] < (1 + m) * self.img_w)
            valid &= (und_xy[1] > -m * self.img_h) & (und_xy[1] < (1 + m) * self.img_h)
            rays = self.Kinv @ np.vstack([und_xy, np.ones(u.size)])
            img, _ = cv2.projectPoints(rays.T.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), self.K, self.D)
            img = img.reshape(-1, 2)
            img[~valid] = -1
            mx = img[:, 0].reshape(self.bev_h, self.bev_w).astype(np.float32)
            my = img[:, 1].reshape(self.bev_h, self.bev_w).astype(np.float32)
            inb = (mx >= 0) & (mx <= self.img_w - 1) & (my >= 0) & (my <= self.img_h - 1)
            self._maps = cv2.convertMaps(mx, my, cv2.CV_16SC2) + (inb,)
        return self._maps

    def warp(self, raw):
        import cv2
        m1, m2, _ = self.bev_maps()
        return cv2.remap(raw, m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    def bev_valid_mask(self):
        return self.bev_maps()[2]

    # --- ekstraksi stiker (pipeline HSV LaneDetector.detect, ditambah flag "terpotong")
    def detect_dashes(self, bev_img, lane_cfg=None, edge_px=3):
        """Return list dict(p=[X,Y], d=[dx,dy], area_m2, cut) seperti LaneDetector.detect.
        cut=True bila kontur menyentuh tepi area BEV valid (pusatnya bias -> jangan dipakai untuk VO)."""
        import cv2
        c = lane_cfg or self.cfg["lane"]
        hsv = cv2.cvtColor(bev_img, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array(c["hsv_low"], np.uint8), np.array(c["hsv_high"], np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        k = max(3, int(0.015 * self.ppm) | 1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        valid = self.bev_valid_mask().astype(np.uint8)
        valid[:edge_px, :] = 0
        valid[-edge_px:, :] = 0
        valid[:, :edge_px] = 0
        valid[:, -edge_px:] = 0
        border = cv2.erode(valid, np.ones((2 * edge_px + 1, 2 * edge_px + 1), np.uint8)) == 0
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        dash_area = c["dash_length_m"] * c["dash_width_m"]
        out = []
        for cnt in contours:
            area_m2 = cv2.contourArea(cnt) / self.ppm ** 2
            if not (c["min_area_ratio"] * dash_area <= area_m2 <= c["max_area_ratio"] * dash_area):
                continue
            (_, _), (w, h), _ = cv2.minAreaRect(cnt)
            if min(w, h) < 1 or max(w, h) / min(w, h) < c["min_aspect"]:
                continue
            M = cv2.moments(cnt)
            if M["m00"] == 0:
                continue
            cu, cv_ = M["m10"] / M["m00"], M["m01"] / M["m00"]
            vx, vy, _, _ = cv2.fitLine(cnt, cv2.DIST_L2, 0, 0.01, 0.01).flatten()
            p = np.array(self.bev_to_world(cu, cv_), dtype=float)
            d = np.array(self.bev_to_world(cu + vx, cv_ + vy), dtype=float) - p
            d /= np.linalg.norm(d) + 1e-12
            if d[0] < 0:
                d = -d
            pts = cnt.reshape(-1, 2)
            cut = bool(border[pts[:, 1].clip(0, self.bev_h - 1), pts[:, 0].clip(0, self.bev_w - 1)].any())
            out.append(dict(p=p, d=d, area_m2=area_m2, cut=cut, length_m=max(w, h) / self.ppm))
        return out


# ----------------------------------------------------------------------------- video
def read_video_frames(run=RUN_ID, start=0, stop=None, raw_w=640):
    """Generator (index, raw_frame 640x360) dari video.mp4 run (panel kiri = kamera mentah)."""
    import cv2
    cap = cv2.VideoCapture(os.path.join(run_dir(run), "video.mp4"))
    if start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    i = start
    while stop is None or i < stop:
        ok, f = cap.read()
        if not ok:
            break
        yield i, f[:, :raw_w].copy()
        i += 1
    cap.release()


# ----------------------------------------------------------------------------- lintasan
def load_waypoints():
    return np.loadtxt(os.path.join(data_dir(), "track_waypoints_m.csv"), delimiter=",", skiprows=1)


def smooth_track(wp, smooth_m=0.01, lead_in=0.3, ds=0.002):
    """Spline penghalus kubik terhadap panjang busur (residu RMS ~ smooth_m), lalu perpanjang lurus
    sejauh lead_in [m] ke belakang searah tangen awal. Return (xy [N,2], s_wp_on_curve, resid_rms)."""
    from scipy.interpolate import UnivariateSpline
    wp = np.asarray(wp, dtype=float)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(wp, axis=0), axis=1))])
    n = len(wp)
    S = n * smooth_m ** 2               # sum kuadrat residu per sumbu ~ n * smooth^2
    sx = UnivariateSpline(s, wp[:, 0], k=3, s=S)
    sy = UnivariateSpline(s, wp[:, 1], k=3, s=S)
    resid = np.hypot(sx(s) - wp[:, 0], sy(s) - wp[:, 1])
    ss = np.arange(0, s[-1] + 1e-9, ds / 4)
    xy = np.stack([sx(ss), sy(ss)], axis=1)
    # resample ke jarak busur seragam
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    g = np.arange(0, arc[-1], ds)
    xy = np.stack([np.interp(g, arc, xy[:, 0]), np.interp(g, arc, xy[:, 1])], axis=1)
    if lead_in > 0:
        t0 = xy[min(5, len(xy) - 1)] - xy[0]
        t0 /= np.linalg.norm(t0)
        back = np.arange(lead_in, 0, -ds)[:, None]
        xy = np.vstack([xy[0] - back * t0, xy])
    # posisi waypoint pada kurva (panjang busur dari awal kurva termasuk lead-in)
    s_wp = np.array([np.argmin(np.hypot(xy[:, 0] - p[0], xy[:, 1] - p[1])) for p in wp]) * ds
    return xy, s_wp, float(np.sqrt(np.mean(resid ** 2)))


class DensePath:
    """Path rapat dengan antarmuka yang dipakai FovPathEnv (xy, heading, s, n, nearest, point_at_distance)."""

    def __init__(self, xy):
        from path_utils import RefPath
        self.xy = np.asarray(xy, dtype=float)
        x, y = self.xy[:, 0], self.xy[:, 1]
        hd = np.arctan2(np.diff(y), np.diff(x))
        self.heading = np.append(hd, hd[-1])
        seg = np.linalg.norm(np.diff(self.xy, axis=0), axis=1)
        self.s = np.concatenate([[0.0], np.cumsum(seg)])
        self.n = len(self.xy)
        self.waypoints = self.xy[[0, -1]]
        self._rp = RefPath.__new__(RefPath)
        self._rp.xy, self._rp.n = self.xy, self.n
        self._last = 0

    def nearest(self, p):
        # pencarian lokal di sekitar indeks terakhir (path tidak memotong dirinya sendiri)
        lo = max(0, self._last - 400)
        hi = min(self.n, self._last + 400)
        d = (self.xy[lo:hi, 0] - p[0]) ** 2 + (self.xy[lo:hi, 1] - p[1]) ** 2
        j = lo + int(np.argmin(d))
        if j in (lo, hi - 1) and (lo > 0 or hi < self.n):
            d = (self.xy[:, 0] - p[0]) ** 2 + (self.xy[:, 1] - p[1]) ** 2
            j = int(np.argmin(d))
        self._last = j
        return j

    def reset_search(self, idx=0):
        self._last = idx

    def point_at_distance(self, start_idx, p, R):
        from path_utils import RefPath
        return RefPath.point_at_distance(self._rp, start_idx, p, R)

    def curvature(self, win=7):
        dh = np.diff(np.unwrap(self.heading))
        ds = np.maximum(np.diff(self.s), 1e-9)
        k = np.append(dh / ds, dh[-1] / ds[-1])
        return np.convolve(k, np.ones(win) / win, mode="same")


def random_car_path(rng, min_radius=0.4, length=(3.0, 5.0), lead_in=0.3, ds=0.002, smooth_len=0.15, k_lo_frac=None):
    """Path acak untuk training mobil: lurus lead_in, lalu segmen lurus/busur bergantian.
    |kappa| <= 1/min_radius dijamin (kelengkungan dihaluskan dengan rata-rata bergerak, yang tidak menaikkan |kappa|).
    Belokan per busur dibatasi <= 150 deg. k_lo_frac (opsional): |kappa| busur ~ U(k_lo_frac * kmax, kmax) agar tikungan
    seketat R_min benar-benar muncul (default None = U(0.3, kmax), perilaku lama). Return DensePath."""
    L = rng.uniform(*length)
    kmax = 1.0 / min_radius
    k_lo = 0.3 if k_lo_frac is None else max(0.3, k_lo_frac * kmax)
    ks = []
    n_lead = int(lead_in / ds)
    ks.extend([0.0] * n_lead)
    while len(ks) * ds < L + lead_in:
        if rng.random() < 0.3:
            seg, k = rng.uniform(0.15, 0.8), 0.0
        else:
            k = rng.choice([-1, 1]) * rng.uniform(k_lo, kmax)
            seg = min(rng.uniform(0.2, 1.2), np.deg2rad(150) / abs(k))
        ks.extend([k] * int(seg / ds))
    k = np.array(ks[: int((L + lead_in) / ds)])
    w = max(1, int(smooth_len / ds))
    k = np.convolve(np.pad(k, (w // 2, w - 1 - w // 2), mode="edge"), np.ones(w) / w, mode="valid")
    k[:n_lead // 2] = 0.0
    hd = np.concatenate([[0.0], np.cumsum(k[:-1] * ds)])
    xy = np.stack([np.cumsum(np.cos(hd) * ds), np.cumsum(np.sin(hd) * ds)], axis=1)
    xy = np.vstack([[0.0, 0.0], xy[:-1]])
    return DensePath(xy)


def s_curve_path(rng, straight1=(0.2, 0.5), r1=(0.8, 1.2), r2=(0.5, 0.8), straight2=(0.5, 0.9), length=(2.5, 3.5),
                 lead_in=0.3, ds=0.002, smooth_len=0.15, max_turn_deg=150.0):
    """Path S-curve "mirip lintasan nyata": lead-in lurus, lurus straight1 -> busur R ~ r1 -> busur BERLAWANAN R ~ r2 ->
    lurus straight2, arah belokan pertama acak, panjang total (tanpa lead-in) ~ length. Panjang kedua busur = sisa panjang
    dibagi acak (35-65 %); sudut belok tiap busur dibatasi max_turn_deg (kelebihan panjang menjadi lurus di akhir).
    Kelengkungan dihaluskan seperti random_car_path. Return DensePath."""
    L = rng.uniform(*length)
    s1, s2 = rng.uniform(*straight1), rng.uniform(*straight2)
    R1, R2 = rng.uniform(*r1), rng.uniform(*r2)
    sign = rng.choice([-1, 1])
    f = rng.uniform(0.35, 0.65)
    rest = max(L - s1 - s2, 0.2)
    cap = np.deg2rad(max_turn_deg)
    a1, a2 = min(f * rest, cap * R1), min((1 - f) * rest, cap * R2)
    s2 += rest - a1 - a2
    segs = [(lead_in, 0.0), (s1, 0.0), (a1, sign / R1), (a2, -sign / R2), (s2, 0.0)]
    k = np.concatenate([np.full(int(round(sl / ds)), kk) for sl, kk in segs])
    n_lead = int(lead_in / ds)
    w = max(1, int(smooth_len / ds))
    k = np.convolve(np.pad(k, (w // 2, w - 1 - w // 2), mode="edge"), np.ones(w) / w, mode="valid")
    k[:n_lead // 2] = 0.0
    hd = np.concatenate([[0.0], np.cumsum(k[:-1] * ds)])
    xy = np.stack([np.cumsum(np.cos(hd) * ds), np.cumsum(np.sin(hd) * ds)], axis=1)
    xy = np.vstack([[0.0, 0.0], xy[:-1]])
    return DensePath(xy)


def path_min_radius(path):
    """R_min NYATA path = 1 / max |d heading / ds|."""
    return float(1.0 / np.max(np.abs(np.gradient(np.unwrap(path.heading), path.s))))


def dash_centers_on_path(path, period, s0, s_end=None):
    """Pusat stiker (posisi, arah) setiap `period` meter mulai dari panjang busur s0."""
    s_end = path.s[-1] if s_end is None else s_end
    ss = np.arange(s0, s_end + 1e-9, period)
    x = np.interp(ss, path.s, path.xy[:, 0])
    y = np.interp(ss, path.s, path.xy[:, 1])
    hd = np.interp(ss, path.s, np.unwrap(path.heading))
    return np.stack([x, y], axis=1), hd, ss

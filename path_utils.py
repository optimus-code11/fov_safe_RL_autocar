"""Reference path dan geometri, port dari kode MATLAB paper."""
import numpy as np
from scipy.interpolate import PchipInterpolator


def wrap_to_pi(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class RefPath:
    """Path halus dari waypoint: interpolasi pchip terhadap panjang busur waypoint (sama dgn MATLAB)."""

    def __init__(self, waypoints: np.ndarray, num_samples: int = 3000):
        wp = np.asarray(waypoints, dtype=float)
        s_wp = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(wp, axis=0), axis=1))])
        s = np.linspace(0, s_wp[-1], num_samples)
        x = PchipInterpolator(s_wp, wp[:, 0])(s)
        y = PchipInterpolator(s_wp, wp[:, 1])(s)
        self.waypoints = wp
        self.xy = np.stack([x, y], axis=1)
        hd = np.arctan2(np.diff(y), np.diff(x))
        self.heading = np.append(hd, hd[-1])
        seg = np.linalg.norm(np.diff(self.xy, axis=0), axis=1)
        self.s = np.concatenate([[0.0], np.cumsum(seg)])   # panjang busur sebenarnya
        self.n = num_samples

    def nearest(self, p):
        d = (self.xy[:, 0] - p[0]) ** 2 + (self.xy[:, 1] - p[1]) ** 2
        return int(np.argmin(d))

    def point_at_distance(self, start_idx: int, p, R: float):
        """Port findPointAtDistanceOnPath. Mengembalikan (titik, indeks segmen terdekat)."""
        # Versi tervektorisasi dari loop while MATLAB (hasil identik).
        xy = self.xy
        N = self.n
        idx = start_idx
        d0 = np.linalg.norm(xy[idx] - p)
        if abs(d0 - R) < 1e-9:
            return xy[idx].copy(), idx
        if d0 < R:
            d = np.hypot(xy[idx:, 0] - p[0], xy[idx:, 1] - p[1])
            hit = np.flatnonzero(d >= R)
            if hit.size == 0:                       # habis di ujung path
                return xy[-1].copy(), N - 1
            j = idx + hit[0]
            p1, p2 = xy[j - 1], xy[j]
            d1, d2 = d[hit[0] - 1], d[hit[0]]
            t = np.clip((R - d1) / (d2 - d1 + 1e-12), 0, 1)
            return p1 + t * (p2 - p1), j
        else:
            d = np.hypot(xy[:idx + 1, 0] - p[0], xy[:idx + 1, 1] - p[1])
            hit = np.flatnonzero(d[1:] <= R)        # indeks >=1, cari yang terbesar
            if hit.size == 0:
                return xy[0].copy(), 0
            i1 = hit[-1] + 1
            i2 = min(i1 + 1, N - 1)
            p1, p2 = xy[i1], xy[i2]
            d1, d2 = np.linalg.norm(p1 - p), np.linalg.norm(p2 - p)
            t = np.clip((R - d1) / (d2 - d1 + 1e-12), 0, 1)
            return p1 + t * (p2 - p1), i2


def random_waypoints(rng: np.random.Generator, scale: float = 1.0):
    """Path acak maju di sumbu x, kelengkungan bervariasi (kadang setajam path paper)."""
    n = rng.integers(5, 8)
    sharp = rng.uniform(0.2, 1.7)           # dy/dx maksimum; path paper ~1.67
    pts = [np.zeros(2), np.array([rng.uniform(8, 15), 0.0])]
    for _ in range(n - 2):
        dx = rng.uniform(10, 20)
        dy = dx * rng.uniform(-sharp, sharp)
        pts.append(pts[-1] + np.array([dx, dy]))
    wp = np.array(pts) * scale
    # rotasi acak agar policy tidak bergantung pada arah global
    a = rng.uniform(-np.pi, np.pi)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return wp @ R.T

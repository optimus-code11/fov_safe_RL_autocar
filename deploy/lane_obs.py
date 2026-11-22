"""Pengukuran lajur + observasi RL dari keluaran LaneDetector. HANYA numpy + math -> bisa dijalankan di Pi.

Dipakai bersama oleh simulator (car_env.CarEnv, obs_mode="detector") dan nanti oleh kode deployment di Pi,
supaya policy melihat observasi yang dibentuk dengan kode yang SAMA persis.

  LaneFinish   tiruan persis LaneDetector._finish (pi_code/lane_detector.py): dari daftar stiker
               (pusat p, sumbu d) di frame kendaraan -> has_lock, cte, he, lookahead_lat, n_dashes.
               Termasuk penolakan lompatan CTE > max_jump_m (lalu re-akuisisi di frame berikutnya).
  LaneMeas     wadah hasil (field sama dengan LaneResult di Pi, tanpa gambar debug).
  ObsBuilder   LaneResult/LaneMeas + keadaan aktuator -> vektor observasi RL (layout obs_version 1/2 FovPathEnv),
               dengan "tahan nilai valid terakhir" saat lock hilang, seperti stanley_field.py menahan setir.

Konvensi (sama dengan Pi): X maju, Y kiri; cte + = garis di KIRI mobil; he + = garis berbelok ke kiri;
delta + = belok kiri.
"""
import math

import numpy as np


class LaneMeas:
    __slots__ = ("has_lock", "cte", "he", "n_dashes", "lookahead_lat")

    def __init__(self):
        self.has_lock = False
        self.cte = 0.0
        self.he = 0.0
        self.n_dashes = 0
        self.lookahead_lat = 0.0


class LaneFinish:
    """Tiruan LaneDetector._finish. dashes: list (p, d) dengan p = array [X, Y] pusat stiker dan
    d = vektor satuan sumbu stiker (d[0] >= 0) atau None (mode YOLO: hanya pusat)."""

    def __init__(self, lane_offset_m=0.0, max_jump_m=0.10, consist_deg=35.0):
        self.lane_offset = float(lane_offset_m)
        self.max_jump = float(max_jump_m)
        self.consist = math.radians(consist_deg)
        self.last_cte = None

    @classmethod
    def from_lane_cfg(cls, lane_cfg):
        return cls(lane_cfg.get("lane_offset_m", 0.0), lane_cfg.get("max_jump_m", 0.10))

    def reset(self):
        self.last_cte = None

    def __call__(self, dashes, rho=0.4):
        r = LaneMeas()
        direction = None
        dashes = sorted(dashes, key=lambda t: t[0][0])     # urut dari yang paling dekat (X kecil)
        r.n_dashes = len(dashes)
        if dashes and (dashes[0][1] is not None or len(dashes) >= 2):
            p1, d1 = dashes[0][0], dashes[0][1]
            direction = d1
            if len(dashes) >= 2:
                p2 = dashes[1][0]
                dd = np.asarray(p2, dtype=float) - p1
                if np.linalg.norm(dd) > 1e-6:
                    dd = dd / np.linalg.norm(dd)
                    # garis antar-pusat hanya dipakai jika konsisten dengan sumbu stiker (< 35 derajat)
                    if d1 is None:
                        direction = dd if dd[0] > 0 else -dd
                    elif dd[0] > 0 and abs(math.atan2(dd[0] * d1[1] - dd[1] * d1[0], dd @ d1)) < self.consist:
                        direction = dd
        if direction is not None:
            p1 = dashes[0][0]
            he = math.atan2(direction[1], direction[0])
            cte = p1[1] * direction[0] - p1[0] * direction[1] - self.lane_offset
            if abs(direction[0]) > 1e-6:
                t = (rho - p1[0]) / direction[0]
                r.lookahead_lat = float(p1[1] + t * direction[1] - self.lane_offset)
            if self.last_cte is not None and abs(cte - self.last_cte) > self.max_jump:
                r.has_lock = False
                self.last_cte = None            # izinkan re-akuisisi pada frame berikutnya
            else:
                r.has_lock = True
                r.cte, r.he = float(cte), float(he)
                self.last_cte = cte
        return r


def lookahead_alpha(lookahead_lat, rho):
    """Sudut garis di look-ahead dari offset lateral pada X = rho (sama dengan blf_steer di Pi)."""
    return math.asin(max(-0.9999, min(0.9999, lookahead_lat / rho)))


CAR_OBS_NAMES = ["he/(pi/4)", "alpha/alpha_bar", "cte/cte_scale", "delta_sent/delta_max", "a_prev", "v/v_nom"]
CAR_OBS_MIRROR = [-1, -1, -1, -1, -1, 1]
CTE_SCALE = 0.10      # [m]   normalisasi cte (obs_version 3)
V_NOM = 0.20          # [m/s] normalisasi v (obs_version 3)


class ObsBuilder:
    """Observasi RL dari pengukuran kamera.
      v1/v2 (layout FovPathEnv._obs, untuk perbandingan):
        [psi/(pi/4), alpha/alpha_bar, ct/rho, psi_la/(pi/2), delta/delta_max, a_prev, v/v_nom] (+ [kappa/kappa_max])
        dengan psi = psi_la = he, ct = cte, kappa = 0, v/v_nom = 1.
      v3 (mobil; HANYA besaran yang tersedia di Pi):
        [he/(pi/4), alpha/alpha_bar, cte/0.10, delta_sent/delta_max, a_prev, v/0.20]
        alpha = asin(clip(lookahead_lat / rho)), delta_sent = sudut terkirim langkah sebelumnya (setelah RateLimiter
        dan saturasi), a_prev = perintah sebelumnya / delta_max (setelah "tahan saat lock hilang"),
        v = kecepatan nominal yang diberikan pemanggil (di Pi: nilai setelan, bukan encoder).
    Saat has_lock False, he/alpha/cte ditahan di nilai valid terakhir (0 bila belum pernah lock)."""

    def __init__(self, rho, alpha_bar, delta_max, obs_version=1, kappa_max=1.0):
        if obs_version not in (1, 2, 3):
            raise ValueError("obs_version harus 1, 2, atau 3")
        self.rho, self.alpha_bar, self.delta_max = float(rho), float(alpha_bar), float(delta_max)
        self.obs_version, self.kappa_max = obs_version, float(kappa_max)
        self.held = (0.0, 0.0, 0.0)

    def reset(self):
        self.held = (0.0, 0.0, 0.0)

    def measurements(self, lane):
        if lane.has_lock:
            self.held = (lane.he, lookahead_alpha(lane.lookahead_lat, self.rho), lane.cte)
        return self.held

    def __call__(self, lane, delta_sent, a_prev, v=None):
        psi, alpha, ct = self.measurements(lane)
        if self.obs_version == 3:
            return np.array([psi / (math.pi / 4), alpha / self.alpha_bar, ct / CTE_SCALE,
                             delta_sent / self.delta_max, a_prev, (V_NOM if v is None else v) / V_NOM],
                            dtype=np.float32)
        vals = [psi / (math.pi / 4), alpha / self.alpha_bar, ct / self.rho, psi / (math.pi / 2),
                delta_sent / self.delta_max, a_prev, 1.0]
        if self.obs_version == 2:
            vals.append(0.0)
        return np.array(vals, dtype=np.float32)

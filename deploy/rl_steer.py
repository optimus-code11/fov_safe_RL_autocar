"""Kontroler setir PPO-Lagrangian untuk Raspberry Pi. HANYA numpy (tanpa torch).

  from rl_steer import RLSteer
  rl = RLSteer("models/policy_car.npz", v_obs=0.11)       # sekali di awal
  ...per frame (setelah lane.detect):
  delta = rl.act(res, last_delta_sent)                   # bila res.has_lock
  ...setelah keputusan akhir (termasuk "tahan setir" saat lock hilang):
  rl.commit(delta_cmd)

Observasi dibentuk oleh lane_obs.ObsBuilder (file yang SAMA dengan simulator, obs_version 3):
  [he/(pi/4), alpha/alpha_bar, cte/0.10, delta_sent/delta_max, a_prev, v/0.20]
  alpha = asin(clip(lookahead_lat / rho)); delta_sent = sudut terkirim frame sebelumnya (setelah RateLimiter +
  saturasi); a_prev = perintah frame sebelumnya / delta_max; v = kecepatan nominal v_obs [m/s] (setelan, bukan encoder).
Policy: MLP 2 x 64 tanh, keluaran rata-rata Gaussian (deterministik), opsional simetris kiri-kanan:
  mu(o) = (f(o) - f(M o)) / 2 ; delta = delta_max * clip(mu, -1, 1).
Tanda: delta + = belok KIRI, cte + = garis di kiri mobil (sama dengan LaneDetector dan stanley_steer).
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lane_obs import ObsBuilder  # noqa: E402


class RLSteer:
    def __init__(self, npz_path, v_obs=0.11, max_steer_deg=None):
        z = np.load(npz_path, allow_pickle=False)
        self.W = [z[f"W{i}"].astype(np.float64) for i in range(3)]
        self.b = [z[f"b{i}"].astype(np.float64) for i in range(3)]
        self.symmetric = bool(z["symmetric"])
        self.mirror = z["mirror"].astype(np.float64)
        self.obs_version = int(z["obs_version"])
        self.delta_max = float(z["delta_max"])
        if max_steer_deg is not None and abs(math.radians(max_steer_deg) - self.delta_max) > 1e-6:
            raise ValueError(f"vehicle.max_steer_deg {max_steer_deg} != delta_max policy {math.degrees(self.delta_max):.1f}")
        self.obsb = ObsBuilder(float(z["rho"]), float(z["alpha_bar"]), self.delta_max, self.obs_version)
        self.v_obs = float(v_obs)
        # filter orde-1 perintah (ikut training; .npz lama tanpa kunci ini -> 0 = mati, perilaku lama)
        self.beta = float(z["act_filter_beta"]) if "act_filter_beta" in z.files else 0.0
        self.a_prev = 0.0
        self.last_obs = None

    def reset(self):
        self.obsb.reset()
        self.a_prev = 0.0

    def _f(self, o):
        h = np.tanh(self.W[0] @ o + self.b[0])
        h = np.tanh(self.W[1] @ h + self.b[1])
        return self.W[2] @ h + self.b[2]

    def action(self, obs):
        """Aksi deterministik in [-1, 1] dari observasi (sama dengan RLPolicy.act di simulator)."""
        o = np.asarray(obs, dtype=np.float64)
        mu = 0.5 * (self._f(o) - self._f(o * self.mirror)) if self.symmetric else self._f(o)
        return float(np.clip(mu[0], -1.0, 1.0))

    def observe(self, res, last_delta_sent):
        """res: LaneResult (has_lock, cte, he, lookahead_lat). Wajib dipanggil SETIAP frame (juga saat lock hilang)."""
        d = max(-self.delta_max, min(self.delta_max, float(last_delta_sent)))
        self.last_obs = self.obsb(res, d, self.a_prev, v=self.v_obs)
        return self.last_obs

    def act(self, res, last_delta_sent):
        """observe + aksi -> delta [rad]. Bila beta > 0: delta = prev + beta (a delta_max - prev), prev = perintah akhir
        frame sebelumnya (commit) -- sama dengan car_env.CarEnv.rl_command."""
        return self.filtered(self.action(self.observe(res, last_delta_sent)))

    def filtered(self, a):
        cmd = a * self.delta_max
        if self.beta:
            prev = self.a_prev * self.delta_max
            cmd = prev + self.beta * (cmd - prev)
        return cmd

    def commit(self, delta_cmd):
        """Catat perintah akhir frame ini (setelah 'tahan saat lock hilang') sebagai a_prev frame berikutnya."""
        self.a_prev = max(-1.0, min(1.0, float(delta_cmd) / self.delta_max))

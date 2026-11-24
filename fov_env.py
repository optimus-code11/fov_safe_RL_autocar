"""Gymnasium environment: path following dengan batasan FOV sebagai CMDP.

Kinematika & konvensi tanda SAMA dengan kode MATLAB paper:
  state = titik depan/sensor (x, y, theta)
  x += v cos(th) dt ; y += v sin(th) dt ; th += (v/L) tan(delta) dt
  crossTrack = lateral titik path terdekat di frame kendaraan (+ = path di kiri)
  psi_err    = wrap(theta_ref - theta)       (+ = path mengarah ke kiri)
  alpha      = asin(y_r / rho), y_r = lateral look-ahead point di frame kendaraan
Catatan: dokumen penurunan memakai psi = theta - theta_d (tanda kebalikan psi_err).

Aksi a in [-1,1] -> delta_cmd = delta_max * a, lalu: delay -> rate limit -> saturasi
(urutan rate limit -> saturasi sama dengan MATLAB). Cost dikembalikan di info["cost"].
"""
from collections import deque
from copy import deepcopy

import gymnasium as gym
import numpy as np

from config import EnvConfig, PAPER_WAYPOINTS
from path_utils import RefPath, random_waypoints, wrap_to_pi

OBS_NAMES = ["psi_err/(pi/4)", "alpha/alpha_bar", "e_y/rho", "psi_la/(pi/2)",
             "delta/delta_max", "a_prev", "v/v_nom"]            # obs_version 1 (lama)
OBS_NAMES_V2 = OBS_NAMES + ["kappa_la/kappa_max"]              # obs_version 2


def obs_names(obs_version: int = 1):
    if obs_version == 3:
        from lane_obs import CAR_OBS_NAMES
        return CAR_OBS_NAMES
    return OBS_NAMES_V2 if obs_version == 2 else OBS_NAMES


def obs_mirror(obs_version: int = 1):
    """Cermin kiri-kanan: besaran lateral (termasuk kappa) berganti tanda, kecepatan tidak."""
    if obs_version == 3:                      # mobil (car_env.CarEnv): [he, alpha, cte, delta, a_prev, v]
        from lane_obs import CAR_OBS_MIRROR
        return np.array(CAR_OBS_MIRROR, dtype=np.float32)
    m = [-1, -1, -1, -1, -1, -1, 1]
    return np.array(m + [-1] if obs_version == 2 else m, dtype=np.float32)


def obs_version_from_dim(obs_dim: int) -> int:
    return {7: 1, 8: 2, 6: 3}[obs_dim]


class FovPathEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg: EnvConfig, eval_mode: bool = False, waypoints=None, v_override=None):
        super().__init__()
        if getattr(cfg, "car", None) is not None and type(self) is FovPathEnv:
            raise ValueError("Preset car harus memakai car_env.CarEnv (car_env.make_env), bukan FovPathEnv")
        self.cfg = cfg
        self.eval_mode = eval_mode
        self.fixed_waypoints = waypoints
        self.v_override = v_override
        if cfg.obs_version not in ((1, 2, 3) if getattr(cfg, "car", None) is not None else (1, 2)):
            raise ValueError(f"obs_version harus 1 atau 2 (3 hanya untuk preset car), bukan {cfg.obs_version}")
        if cfg.err_norm not in ("rho", "abs") or cfg.err_shape not in ("quad", "lin_quad"):
            raise ValueError(f"err_norm/err_shape tidak dikenal: {cfg.err_norm}/{cfg.err_shape}")
        if getattr(cfg, "car", None) is None and (cfg.err_source != "geo" or cfg.cte_cost_source != "geo"
                                                  or cfg.he_cost_mode is not None):
            raise ValueError("err_source / cte_cost_source / he_cost_mode hanya untuk preset car (CarEnv)")
        n_obs = len(obs_names(cfg.obs_version))
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(n_obs,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self._path_cache = {}

    # ------------------------------------------------------------------ geometri
    def _measure(self, state):
        """Hitung (idx_nearest, ct, psi_err, alpha, psi_la, h) dari state sebenarnya."""
        px, py, th = state
        p = np.array([px, py])
        idx = self.path.nearest(p)
        dxp, dyp = self.path.xy[idx] - p
        ct = dyp * np.cos(th) - dxp * np.sin(th)
        psi = wrap_to_pi(self.path.heading[idx] - th)
        rho_pt, rho_idx = self.path.point_at_distance(idx, p, self.rho)
        dx, dy = rho_pt - p
        y_r = -np.sin(th) * dx + np.cos(th) * dy
        alpha = np.arcsin(np.clip(y_r / max(self.rho, 1e-9), -0.999999, 0.999999))
        psi_la = wrap_to_pi(self.path.heading[rho_idx] - th)   # arah garis di look-ahead (terlihat kamera)
        h = np.sin(self.alpha_max) ** 2 - np.sin(alpha) ** 2
        # kelengkungan rata-rata path antara titik terdekat dan look-ahead (+ = belok kiri)
        ds = self.path.s[rho_idx] - self.path.s[idx]
        kappa_la = wrap_to_pi(self.path.heading[rho_idx] - self.path.heading[idx]) / ds if ds > 1e-6 else 0.0
        return dict(idx=idx, ct=ct, psi=psi, alpha=alpha, psi_la=psi_la, h=h, rho_pt=rho_pt, kappa_la=kappa_la)

    def _obs(self, m):
        c, r = self.cfg, self.np_random
        alpha = m["alpha"] + r.normal(0, np.deg2rad(c.obs_noise_alpha_deg))
        psi = m["psi"] + r.normal(0, np.deg2rad(c.obs_noise_psi_deg))
        ct = m["ct"] + r.normal(0, c.obs_noise_ct_frac * self.rho)
        psi_la = m["psi_la"] + r.normal(0, np.deg2rad(c.obs_noise_psi_deg))
        v2 = c.obs_version == 2
        # noise kappa hanya diambil di v2 (setelah 4 noise lama -> aliran RNG v1 tidak berubah)
        kappa = m["kappa_la"] + r.normal(0, c.obs_noise_kappa_frac * self.kappa_max) if v2 else 0.0
        if c.blind_when_out_of_fov:
            # noise tetap diambil di atas agar aliran RNG sama dengan mode non-buta
            if abs(m["alpha"]) >= self.alpha_max and self._held is not None:
                psi, alpha, ct, psi_la, kappa = self._held   # garis di luar FOV: tahan nilai valid terakhir
            else:
                self._held = (psi, alpha, ct, psi_la, kappa)
        vals = [psi / (np.pi / 4), alpha / self.alpha_max, ct / self.rho, psi_la / (np.pi / 2),
                self.delta / self.delta_max_nom, self.a_prev, self.v / self.cfg.vehicle.v]
        if v2:
            vals.append(kappa / self.kappa_max)
        return np.array(vals, dtype=np.float32)

    # ------------------------------------------------------------------ gym API
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        c, veh, r = self.cfg, self.cfg.vehicle, self.np_random
        dr = not self.eval_mode

        if self.eval_mode or not c.random_path:
            wp = self.fixed_waypoints if self.fixed_waypoints is not None else PAPER_WAYPOINTS * veh.path_scale
            key = wp.tobytes()
            if key not in self._path_cache:
                self._path_cache[key] = RefPath(wp)
            self.path = self._path_cache[key]
        else:
            self.path = RefPath(random_waypoints(r, veh.path_scale), num_samples=2000)

        # parameter (dengan domain randomization saat training)
        self.v = veh.v * (r.uniform(*c.v_range) if dr else 1.0)
        if self.v_override is not None:
            self.v = self.v_override
        self.L = veh.L * (1 + r.uniform(-c.L_rand, c.L_rand) if dr else 1.0)
        self.delta_max_nom = veh.delta_max
        self.delta_max = veh.delta_max * (1 + r.uniform(-c.delta_max_rand, c.delta_max_rand) if dr else 1.0)
        self.rate_max = veh.delta_rate_max * (r.uniform(*c.rate_rand) if dr else 1.0)
        self.delay = int(r.integers(c.delay_range[0], c.delay_range[1] + 1)) if dr else veh.delay_steps
        self.steer_offset = np.deg2rad(r.uniform(-c.steer_offset_deg, c.steer_offset_deg)) if dr else 0.0
        self.rho, self.alpha_max, self.dt = veh.rho, veh.alpha_max, veh.dt
        self.kappa_max = np.tan(veh.delta_max) / veh.L      # kelengkungan maks kendaraan (nominal) [1/m]

        # state awal
        if self.eval_mode:
            self.state = np.array([*self.path.xy[0], 0.0]) if self.fixed_waypoints is None \
                else np.array([*self.path.xy[0], self.path.heading[0]])
        else:
            for _ in range(100):
                i0 = 0
                n = np.array([-np.sin(self.path.heading[i0]), np.cos(self.path.heading[i0])])
                p0 = self.path.xy[i0] + n * r.uniform(-c.init_ct_frac, c.init_ct_frac) * self.rho
                th0 = self.path.heading[i0] + np.deg2rad(r.uniform(-c.init_psi_deg, c.init_psi_deg))
                self.state = np.array([*p0, th0])
                if abs(self._measure(self.state)["alpha"]) < 0.8 * self.alpha_max:
                    break

        self.delta = 0.0
        self.a_prev = 0.0
        self.cmd_queue = deque([0.0] * self.delay)
        self.k = 0
        self._held = None                      # pengukuran valid terakhir (mode buta)
        self.m = self._measure(self.state)
        self.goal = self.path.xy[-1]
        return self._obs(self.m), self._info(cost=0.0)

    def _info(self, cost, cost_e=0.0):
        m = self.m
        return dict(cost=cost, cost_e=cost_e, ct=m["ct"], psi=m["psi"], alpha=m["alpha"], h=m["h"], delta=self.delta,
                    x=self.state[0], y=self.state[1], theta=self.state[2], s=self.path.s[m["idx"]],
                    rho_pt=m["rho_pt"])

    def step_delta(self, delta_feed):
        """Langkah dengan perintah steering [rad] (dipakai juga oleh Stanley)."""
        c = self.cfg
        # delay
        self.cmd_queue.append(delta_feed)
        d_cmd = self.cmd_queue.popleft()
        # rate limit -> saturasi (urutan sama dgn MATLAB)
        step = np.clip(d_cmd - self.delta, -self.rate_max * self.dt, self.rate_max * self.dt)
        self.delta = float(np.clip(self.delta + step, -self.delta_max, self.delta_max))

        px, py, th = self.state
        omega = self.v / self.L * np.tan(self.delta + self.steer_offset)
        self.state = np.array([px + self.v * np.cos(th) * self.dt,
                               py + self.v * np.sin(th) * self.dt,
                               wrap_to_pi(th + omega * self.dt)])
        s_old = self.path.s[self.m["idx"]]
        self.m = m = self._measure(self.state)
        self.k += 1

        # reward (Bagian 3.3)
        if c.progress_mode == "cos_psi":
            progress = np.cos(m["psi"])
        else:
            progress = (self.path.s[m["idx"]] - s_old) / (self.v * self.dt)
        a = delta_feed / self.delta_max_nom
        if c.err_norm == "abs":                      # satuan absolut: ct/e_ref, psi/psi_ref
            f = (lambda x: x * x) if c.err_shape == "quad" else (lambda x: abs(x) + x * x)
            r = (-c.w_psi * f(m["psi"] / np.deg2rad(c.psi_ref_deg)) - c.w_alpha * (m["alpha"] / self.alpha_max) ** 2
                 - c.w_e * f(m["ct"] / c.e_ref) - c.w_dact * (a - self.a_prev) ** 2 + c.w_prog * progress)
        else:                                        # lama (ekspresi persis sama -> hasil bit-identik)
            r = (-c.w_psi * m["psi"] ** 2 - c.w_alpha * (m["alpha"] / self.alpha_max) ** 2
                 - c.w_e * (m["ct"] / self.rho) ** 2 - c.w_dact * (a - self.a_prev) ** 2 + c.w_prog * progress)
        self.a_prev = float(np.clip(a, -1, 1))

        # cost (Bagian 3.4)
        cost = float(abs(m["alpha"]) >= c.cost_margin * self.alpha_max)
        cost_e = float(c.e_max is not None and abs(m["ct"]) >= c.e_max)   # cost kedua: CTE
        lost_fov = abs(m["alpha"]) >= self.alpha_max
        lost_line = abs(m["ct"]) >= self.rho
        terminated = False
        if lost_line or (lost_fov and c.terminate_on_fov_loss):
            terminated = True
            r -= c.fail_penalty
            cost += c.c_term
        reached = (np.linalg.norm(self.state[:2] - self.goal) < self.cfg.vehicle.goal_tol * self.cfg.vehicle.path_scale
                   or m["idx"] >= self.path.n - 2)
        terminated = terminated or reached
        truncated = self.k >= c.max_steps and not terminated
        info = self._info(cost, cost_e)
        info.update(reached=reached, lost_fov=lost_fov, lost_line=lost_line)
        return self._obs(m), float(r), terminated, truncated, info

    def step(self, action):
        a = float(np.clip(np.asarray(action).reshape(-1)[0], -1, 1))
        return self.step_delta(a * self.delta_max_nom)

    # untuk Stanley: pengukuran (dengan noise yang sama seperti observasi RL)
    def measured(self):
        o = self._obs(self.m)
        out = dict(psi=o[0] * np.pi / 4, alpha=o[1] * self.alpha_max, ct=o[2] * self.rho, v=self.v)
        if self.cfg.obs_version == 2:
            out["kappa"] = o[7] * self.kappa_max
        return out

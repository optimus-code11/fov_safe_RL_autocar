"""Environment mobil asli (preset "car"): CarEnv = FovPathEnv + model kendaraan/kamera/aktuator terukur.

Bedanya dengan FovPathEnv (semua dikendalikan CarConfig; preset lama tidak memakai file ini):
  * kecepatan FISIK v_real(t) (ramp + fluktuasi, atau replay profil terukur) TERPISAH dari v_ref
    yang dipakai rumus Stanley (speed_profile Pi). Perintah kecepatan tidak memengaruhi gerak (rpm_min Pi);
  * aktuator persis rantai Pi: RateLimiter (state tidak disaturasi) -> saturasi delta_max (steer_to_us)
    -> delay d langkah -> gain asimetris g_L / g_R + offset roda;
  * kinematika titik poros depan (origin kamera/BEV) bergerak searah roda;
  * obs_mode="detector": stiker dirender sepanjang path, yang terlihat kamera (visible(X, Y) dari bev.yaml + K, D,
    termasuk stiker terpotong tepi) diberi noise lalu diolah lane_obs.LaneFinish (tiruan LaneDetector._finish);
    saat lock hilang perintah ditahan, dan episode GAGAL bila hilang >= lost_frames_stop frame (mobil berhenti).

  make_env(cfg, **kw)  -> CarEnv bila cfg.car ada, selain itu FovPathEnv (perilaku lama).
  PiStanley            Stanley persis kode Pi (fungsi di-import dari data/real/pi_code/controllers.py).
  run_car_episode()    jalankan satu episode, kembalikan log per langkah.
"""
import importlib.util
import math
import os
from collections import deque

import numpy as np

from fov_env import FovPathEnv
from lane_obs import LaneFinish, LaneMeas, ObsBuilder, lookahead_alpha
from path_utils import RefPath, wrap_to_pi

_CAMERA = None
_PI = None


def pi_controllers():
    """Modul controllers.py dari kode Pi (di-import apa adanya, tanpa disalin)."""
    global _PI
    if _PI is None:
        from car_model import data_dir
        p = os.path.join(data_dir(), "pi_code", "controllers.py")
        spec = importlib.util.spec_from_file_location("pi_controllers", p)
        _PI = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_PI)
    return _PI


def camera():
    global _CAMERA
    if _CAMERA is None:
        from car_model import CarCamera
        _CAMERA = CarCamera()
        _CAMERA.visible(0.5, 0.0)            # bangun tabel visibilitas
    return _CAMERA


def make_env(cfg, **kw):
    return CarEnv(cfg, **kw) if getattr(cfg, "car", None) is not None else FovPathEnv(cfg, **kw)


class CarEnv(FovPathEnv):
    def __init__(self, cfg, eval_mode=False, waypoints=None, v_override=None,
                 track=None, dash_s0=None, init_pose=None, v_profile=None, dt_seq=None, init_rl=None):
        """track: path rapat (car_model.DensePath) untuk evaluasi, dash_s0: panjang busur stiker pertama,
        init_pose: (x, y, theta) titik poros depan, v_profile: kecepatan fisik per langkah (replay),
        dt_seq: periode per langkah (replay), init_rl: state awal RateLimiter (None = 0)."""
        if cfg.car is None:
            raise ValueError("CarEnv butuh cfg.car (preset car)")
        super().__init__(cfg, eval_mode=eval_mode, waypoints=waypoints, v_override=v_override)
        c = cfg.car
        if c.obs_mode not in ("detector", "geometric") or c.kinematics not in ("front_axle", "front_point"):
            raise ValueError(f"obs_mode/kinematics tidak dikenal: {c.obs_mode}/{c.kinematics}")
        if cfg.err_source not in ("geo", "det_clean", "mix") or cfg.cte_cost_source not in ("geo", "det_clean") \
                or cfg.he_cost_mode not in (None, "quad", "ind"):
            raise ValueError(f"err_source/cte_cost_source/he_cost_mode tidak dikenal: "
                             f"{cfg.err_source}/{cfg.cte_cost_source}/{cfg.he_cost_mode}")
        uses_det0 = cfg.err_source != "geo" or cfg.cte_cost_source != "geo" or cfg.he_cost_mode is not None
        if uses_det0 and c.obs_mode != "detector":
            raise ValueError("sinyal det_clean / cost HE butuh obs_mode='detector'")
        self.track, self.dash_s0, self.init_pose = track, dash_s0, init_pose
        self.path_kind = "fixed"          # "scurve" / "random" untuk path acak training
        self.v_profile, self.dt_seq, self.init_rl = v_profile, dt_seq, init_rl
        self.cam = camera() if c.visibility == "camera" else None
        pi = pi_controllers()
        self._RateLimiter = pi.RateLimiter

    # ------------------------------------------------------------------ setup
    def reset(self, seed=None, options=None):
        import gymnasium as gym
        gym.Env.reset(self, seed=seed)
        cfg, veh, c, r = self.cfg, self.cfg.vehicle, self.cfg.car, self.np_random
        dr = not self.eval_mode

        if self.track is not None:
            self.path = self.track
            if hasattr(self.path, "reset_search"):
                self.path.reset_search(0)
        elif self.eval_mode and self.fixed_waypoints is not None:
            self.path = RefPath(self.fixed_waypoints, num_samples=4000)
        elif dr and c.train_scurve_prob > 0 and r.random() < c.train_scurve_prob:   # S-curve (preset car_opt)
            from car_model import s_curve_path
            self.path = s_curve_path(r)
            self.path_kind = "scurve"
        else:
            self.path_kind = "random"
            from car_model import random_car_path
            rmin = c.train_min_radius
            if dr and c.train_min_radius_mix is not None:     # campuran (preset car_he)
                u, acc = r.random(), 0.0
                for p_i, (a_i, b_i) in c.train_min_radius_mix:
                    acc += p_i
                    if u < acc:
                        break
                rmin = r.uniform(a_i, b_i)
            elif dr and c.train_min_radius_range is not None:   # bilangan acak hanya ditarik bila DR ini aktif
                rmin = r.uniform(*c.train_min_radius_range)
            if c.train_arc_k_frac is None:
                self.path = random_car_path(r, rmin, c.train_path_len)
            else:
                self.path = random_car_path(r, rmin, c.train_path_len, k_lo_frac=c.train_arc_k_frac)

        # parameter fisik (DR saat training)
        self.L = veh.L * (1 + r.uniform(-cfg.L_rand, cfg.L_rand) if dr else 1.0)
        self.delta_max_nom = veh.delta_max
        self.delta_max = veh.delta_max
        self.rate_max = np.deg2rad(c.steer_rate_deg_s)
        self.rho, self.dt = veh.rho, veh.dt
        self.alpha_max = np.deg2rad(c.alpha_bar_cost_deg)
        self.kappa_max = np.tan(veh.delta_max) / veh.L
        if dr and c.v_range_abs is not None:
            self.v_ss = r.uniform(*c.v_range_abs)
        else:
            self.v_ss = c.v_ss * (r.uniform(*c.v_scale_range) if dr else 1.0)
        if self.v_override is not None:
            self.v_ss = self.v_override
        self.delay = int(r.integers(c.act_delay_range[0], c.act_delay_range[1] + 1)) if dr else c.actuator_delay
        gl, gr = (r.uniform(*c.g_range), r.uniform(*c.g_range)) if dr else (1.0, 1.0)
        self.g_left, self.g_right = c.g_left * gl, c.g_right * gr
        self.wheel_offset = np.deg2rad(c.wheel_offset_deg + (r.uniform(-1, 1) * c.wheel_offset_range_deg if dr else 0.0))
        self.noise_k = r.uniform(*c.noise_scale_range) if dr else 1.0
        # Opsi B: ROI deteksi & delay buatan (bilangan acak HANYA ditarik bila DR-nya aktif -> preset lama identik)
        self.roi = (c.roi_y_half_m, c.roi_x_min_m, c.roi_x_max_m)
        if dr and c.roi_choices:
            self.roi = tuple(c.roi_choices[int(r.integers(len(c.roi_choices)))])
        extra = c.extra_delay_frames
        if dr and tuple(c.extra_delay_range) != (0, 0):
            extra = int(r.integers(c.extra_delay_range[0], c.extra_delay_range[1] + 1))
        self.extra_delay = int(extra)
        self.delay += self.extra_delay

        # stiker sepanjang path
        s0 = self.dash_s0 if self.dash_s0 is not None else (r.uniform(0, c.dash_period) if dr else 0.0)
        ss = np.arange(s0, self.path.s[-1] - 1e-9, c.dash_period)
        hd = np.unwrap(self.path.heading)
        self.dash_s = ss
        self.dash_xy = np.stack([np.interp(ss, self.path.s, self.path.xy[:, 0]),
                                 np.interp(ss, self.path.s, self.path.xy[:, 1])], axis=1)
        self.dash_hd = np.interp(ss, self.path.s, hd)
        self._samp = np.linspace(-0.5, 0.5, 13) * c.dash_length

        # keadaan awal
        if self.init_pose is not None:
            self.state = np.array(self.init_pose, dtype=float)
        elif self.eval_mode:
            self.state = np.array([*self.path.xy[0], self.path.heading[0]])
        else:
            n = np.array([-np.sin(self.path.heading[0]), np.cos(self.path.heading[0])])
            p0 = self.path.xy[0] + n * r.uniform(-cfg.init_ct_frac, cfg.init_ct_frac) * self.rho
            th0 = self.path.heading[0] + np.deg2rad(r.uniform(-cfg.init_psi_deg, cfg.init_psi_deg))
            self.state = np.array([*p0, th0])

        self.k, self.t, self.v, self._ou = 0, 0.0, 0.0, 0.0
        self.a_prev = 0.0
        self.steer_rl = self._RateLimiter(self.rate_max)
        self.steer_rl.reset(0.0 if self.init_rl is None else float(self.init_rl))
        self.delta = float(np.clip(self.steer_rl.y, -self.delta_max, self.delta_max))   # delta_sent
        self.delta_phys = 0.0
        self.cmd_queue = deque([self.delta] * self.delay)
        self.finish = LaneFinish(c.lane_offset_m, c.max_jump_m)
        # detektor BERSIH: instance LaneFinish terpisah (state max_jump sendiri), stiker terlihat TANPA noise/spike.
        # Tidak menarik bilangan acak -> aliran RNG (dan semua hasil lama) tidak berubah.
        self.finish0 = LaneFinish(c.lane_offset_m, c.max_jump_m)
        self.finish0.is_clean = True         # penanda (mis. perekam final_fov.py hanya merekam detektor utama)
        self.det0 = (0.0, 0.0, 0.0)          # (cte, he, alpha) bersih valid terakhir
        self.obsb = ObsBuilder(self.rho, self.alpha_max, self.delta_max_nom, cfg.obs_version, self.kappa_max)
        self.lost = 0
        self._held = None
        self.stopped, self.stop_time, self.n_stops, self._t_go = False, 0.0, 0, 0.0   # lost_mode="resume"
        self._drop_left = 0                  # sisa frame burst lock putus (noise kondisi nyata R1/R2)
        self._jump_left, self._jump_ang = 0, 0.0
        self.curve_w = 0.0
        self.m = self._measure(self.state)
        self.lane = self._detect(self.state)
        self.lost = 0 if self.lane.has_lock else 1
        self.goal = self.path.xy[-1]
        return self._make_obs(), self._info(cost=0.0)

    # ------------------------------------------------------------------ model
    def speed(self):
        """Kecepatan fisik titik poros depan pada langkah ini."""
        c = self.cfg.car
        if self.v_profile is not None:
            return float(self.v_profile[min(self.k, len(self.v_profile) - 1)])
        x = self.t - self._t_go - c.v_t0           # _t_go = 0, kecuali setelah jalan lagi (lost_mode="resume")
        if x <= 0:
            return 0.0
        v = self.v_ss * (1.0 - math.exp(-x / c.v_tau))
        if c.v_fluct_std > 0:
            a = math.exp(-self.dt / c.v_fluct_tau)
            self._ou = a * self._ou + c.v_fluct_std * math.sqrt(1 - a * a) * self.np_random.normal()
            v *= max(0.0, 1.0 + self._ou / max(self.v_ss, 1e-6))
        return v

    def _detect(self, state):
        """Tiruan pipeline kamera -> LaneDetector: stiker terlihat (+ noise) -> LaneFinish."""
        c, r = self.cfg.car, self.np_random
        if c.obs_mode != "detector":
            self.lane0 = LaneMeas()
            return LaneMeas()
        px, py, th = state
        idx = self.m["idx"] if hasattr(self, "m") else self.path.nearest(state[:2])
        s_now = self.path.s[idx]
        sel = np.flatnonzero((self.dash_s > s_now - 0.25) & (self.dash_s < s_now + 1.6))
        dashes, dashes0 = [], []
        if sel.size:
            ct, st = math.cos(th), math.sin(th)
            rel = self.dash_xy[sel] - [px, py]
            cX = ct * rel[:, 0] + st * rel[:, 1]
            cY = -st * rel[:, 0] + ct * rel[:, 1]
            ang = self.dash_hd[sel] - th
            ux, uy = np.cos(ang), np.sin(ang)
            SX = cX[:, None] + ux[:, None] * self._samp[None, :]
            SY = cY[:, None] + uy[:, None] * self._samp[None, :]
            vis = self.cam.visible(SX, SY) if self.cam is not None else np.ones_like(SX, dtype=bool)
            frac = vis.mean(axis=1)
            vis_len = frac * c.dash_length
            ok = (frac > 0) & (vis_len >= c.min_aspect * c.dash_width) & \
                 (vis_len * c.dash_width >= c.min_area_ratio * c.cfg_dash_length * c.dash_width)
            nk = self.noise_k
            if ok.any():                                         # bobot tikungan dari stiker terlihat terdekat (geometris)
                i_n = np.flatnonzero(ok)[np.argmin(cX[ok])]
                a_n = abs(math.degrees(wrap_to_pi(ang[i_n])))
                lo, hi = c.curve_ang_lo_deg, c.curve_ang_hi_deg
                self.curve_w = min(1.0, max(0.0, (a_n - lo) / max(hi - lo, 1e-6)))
            for i in np.flatnonzero(ok):
                v_ = vis[i]
                p = np.array([SX[i, v_].mean(), SY[i, v_].mean()])
                a_ = ang[i]
                d0 = np.array([math.cos(a_), math.sin(a_)])      # stiker bersih (tanpa noise/spike)
                if d0[0] < 0:
                    d0 = -d0
                if self._roi_ok(p):
                    dashes0.append((p.copy(), d0))
                if c.noise_pos > 0 or c.noise_dir_deg > 0:
                    p = p + r.normal(0, c.noise_pos * nk, 2)
                    a_ = a_ + np.deg2rad(r.normal(0, c.noise_dir_deg * nk))
                if c.spike_prob > 0 and r.random() < c.spike_prob:
                    p = p + r.normal(0, c.spike_pos * nk, 2)
                    a_ = a_ + np.deg2rad(r.normal(0, c.spike_dir_deg * nk))
                d = np.array([math.cos(a_), math.sin(a_)])
                if d[0] < 0:
                    d = -d
                if not self._roi_ok(p):                  # ROI deteksi (Opsi B), diterapkan pada pusat terukur
                    continue
                dashes.append((p, d))
        dashes = self._real_noise(dashes)
        lane = self.finish(dashes, rho=self.rho)
        self.lane0 = l0 = self.finish0(dashes0, rho=self.rho)
        if l0.has_lock:
            self.det0 = (l0.cte, l0.he, lookahead_alpha(l0.lookahead_lat, self.rho))
        if lane.has_lock and (c.bias_cte or c.bias_he_deg):
            lane.cte += c.bias_cte
            lane.he += math.radians(c.bias_he_deg)
        return lane

    def _real_noise(self, dashes):
        """Noise kondisi nyata (uji R1/R2) pada stiker TERUKUR (detektor bersih tidak terpengaruh): burst lock putus dan
        lompatan garis (rotasi di sekitar stiker terdekat), keduanya lebih sering di tikungan. Bilangan acak hanya
        ditarik bila kenopnya aktif -> preset lama identik."""
        c, r = self.cfg.car, self.np_random
        nk, w = self.noise_k, self.curve_w
        if c.drop_p0 > 0 or c.drop_p1 > 0:
            if self._drop_left == 0 and r.random() < min(1.0, nk * (c.drop_p0 + (c.drop_p1 - c.drop_p0) * w)):
                pmf = np.asarray(c.drop_len_pmf, dtype=float)
                self._drop_left = 1 + int(r.choice(len(pmf), p=pmf / pmf.sum()))
            if self._drop_left > 0:
                self._drop_left -= 1
                return []
        if (c.jump_p0 > 0 or c.jump_p1 > 0) and dashes:
            if self._jump_left == 0 and r.random() < min(1.0, nk * (c.jump_p0 + (c.jump_p1 - c.jump_p0) * w)):
                self._jump_left = int(r.integers(c.jump_len[0], c.jump_len[1] + 1))
                self._jump_ang = math.radians(r.uniform(*c.jump_deg)) * (1.0 if r.random() < 0.5 else -1.0)
            if self._jump_left > 0:
                self._jump_left -= 1
                cj, sj = math.cos(self._jump_ang), math.sin(self._jump_ang)
                R = np.array([[cj, -sj], [sj, cj]])
                p1 = min(dashes, key=lambda t: t[0][0])[0].copy()
                out = []
                for p, d in dashes:
                    d2 = R @ d
                    out.append((p1 + R @ (p - p1), -d2 if d2[0] < 0 else d2))
                return out
        return dashes

    def _roi_ok(self, p):
        yh, x0, x1 = self.roi if hasattr(self, "roi") else (None, None, None)
        return not ((yh is not None and abs(p[1]) > yh) or (x0 is not None and p[0] < x0)
                    or (x1 is not None and p[0] > x1))

    def _make_obs(self):
        if self.cfg.car.obs_mode == "detector":
            return self.obsb(self.lane, self.delta, self.a_prev, v=self.v_ss)
        return self._obs(self.m)

    def _info(self, cost, cost_e=0.0, cost_he=0.0):
        info = super()._info(cost, cost_e)
        ln = self.lane if hasattr(self, "lane") else LaneMeas()
        l0 = self.lane0 if hasattr(self, "lane0") else LaneMeas()
        info.update(has_lock=ln.has_lock, cte_meas=ln.cte, he_meas=ln.he, lat_rho_meas=ln.lookahead_lat,
                    n_dashes=ln.n_dashes, delta_sent=self.delta, delta_phys=self.delta_phys, v=self.v, t=self.t,
                    lost=self.lost, steer_rl=self.steer_rl.y,
                    cte_det0=self.det0[0], he_det0=self.det0[1], alpha_det0=self.det0[2], lock_det0=l0.has_lock,
                    cost_he=cost_he, stopped=float(getattr(self, "stopped", False)),
                    n_stops=getattr(self, "n_stops", 0))
        return info

    def _errors(self, m):
        """(ct, psi, alpha) untuk reward menurut cfg.err_source."""
        src = self.cfg.err_source
        if src == "geo":
            return m["ct"], m["psi"], m["alpha"]
        if src == "det_clean":
            return self.det0
        w = self.cfg.err_mix
        return tuple((1 - w) * g + w * d for g, d in zip((m["ct"], m["psi"], m["alpha"]), self.det0))

    # ------------------------------------------------------------------ langkah
    def rl_command(self, a, beta=None):
        """Aksi RL in [-1, 1] -> perintah setir [rad], dengan filter orde-1 opsional (beta None = cfg.car.act_filter_beta).
        Sama dengan deploy/rl_steer.RLSteer.act."""
        cmd = float(np.clip(a, -1, 1)) * self.delta_max_nom
        b = self.cfg.car.act_filter_beta if beta is None else beta
        if b:
            prev = self.a_prev * self.delta_max_nom
            cmd = prev + b * (cmd - prev)
        return cmd

    def step(self, action):
        return self.step_delta(self.rl_command(np.asarray(action).reshape(-1)[0]))

    def step_delta(self, delta_feed):
        cfg, c = self.cfg, self.cfg.car
        if c.hold_on_lost and not self.lane.has_lock:
            delta_feed = self.steer_rl.y                    # stanley_field.py: tahan setir selama garis hilang
        dt = float(self.dt_seq[min(self.k, len(self.dt_seq) - 1)]) if self.dt_seq is not None else self.dt
        if c.dt_jitter > 0 and self.dt_seq is None:
            dt = max(0.02, dt + self.np_random.normal(0, c.dt_jitter))
        delta_rl = self.steer_rl(delta_feed, dt)             # RateLimiter Pi (tanpa saturasi)
        self.delta = float(np.clip(delta_rl, -self.delta_max, self.delta_max))   # steer_to_us
        self.cmd_queue.append(self.delta)
        d_app = self.cmd_queue.popleft()
        self.delta_phys = (self.g_left if d_app > 0 else self.g_right) * d_app + self.wheel_offset

        # lost_mode="resume" (stanley_field.py: go = lost < 8, lost dari deteksi frame sebelumnya): diam selama lost >= 8
        resume = c.lost_mode == "resume" and c.obs_mode == "detector"
        if resume:
            was = self.stopped
            self.stopped = self.lost >= c.lost_frames_stop
            if self.stopped:
                self.n_stops += int(not was)
                self.stop_time += dt
            else:
                if was:
                    self._t_go = self.t              # jalan lagi: ramp kecepatan diulang dari 0
                self.stop_time = 0.0
        self.v = v = 0.0 if self.stopped else self.speed()
        px, py, th = self.state
        if c.kinematics == "front_axle":
            hd = th + self.delta_phys
            self.state = np.array([px + v * math.cos(hd) * dt, py + v * math.sin(hd) * dt,
                                   wrap_to_pi(th + v * math.sin(self.delta_phys) / self.L * dt)])
        else:
            self.state = np.array([px + v * math.cos(th) * dt, py + v * math.sin(th) * dt,
                                   wrap_to_pi(th + v / self.L * math.tan(self.delta_phys) * dt)])
        self.t += dt
        self.k += 1
        self.m = m = self._measure(self.state)
        self.lane = self._detect(self.state)
        self.lost = 0 if self.lane.has_lock else self.lost + 1

        # reward (sama dengan FovPathEnv; error menurut cfg.err_source: geometris (default) / detektor bersih / campuran)
        # progres tetap memakai psi geometris (arah gerak sepanjang path)
        e_ct, e_psi, e_alpha = self._errors(m)
        progress = np.cos(m["psi"]) if cfg.progress_mode == "cos_psi" else v / max(self.v_ss, 1e-6)
        if self.stopped:
            progress = 0.0                                  # tidak ada progres selama mobil diam
        a = float(np.clip(delta_feed / self.delta_max_nom, -1, 1))
        if cfg.err_norm == "abs":
            f = (lambda x: x * x) if cfg.err_shape == "quad" else (lambda x: abs(x) + x * x)
            rwd = (-cfg.w_psi * f(e_psi / np.deg2rad(cfg.psi_ref_deg)) - cfg.w_alpha * (e_alpha / self.alpha_max) ** 2
                   - cfg.w_e * f(e_ct / cfg.e_ref) - cfg.w_dact * (a - self.a_prev) ** 2 + cfg.w_prog * progress)
        else:
            rwd = (-cfg.w_psi * e_psi ** 2 - cfg.w_alpha * (e_alpha / self.alpha_max) ** 2
                   - cfg.w_e * (e_ct / self.rho) ** 2 - cfg.w_dact * (a - self.a_prev) ** 2 + cfg.w_prog * progress)
        self.a_prev = a
        if cfg.alive_bonus:                                 # opt4: alive bonus (default 0 = perilaku lama)
            rwd += cfg.alive_bonus

        if c.fov_cost_mode == "lock":                       # kegagalan fisik di mobil = lock hilang
            cost = float(c.obs_mode == "detector" and not self.lane.has_lock)
        else:
            cost = float(abs(m["alpha"]) >= cfg.cost_margin * self.alpha_max)
        ct_c = m["ct"] if cfg.cte_cost_source == "geo" else self.det0[0]
        cost_e = float(cfg.e_max is not None and abs(ct_c) >= cfg.e_max)
        cost_he = 0.0
        if cfg.he_cost_mode == "quad":
            cost_he = float((self.det0[1] / np.deg2rad(cfg.he_cost_ref_deg)) ** 2)
        elif cfg.he_cost_mode == "ind":
            cost_he = float(abs(self.det0[1]) >= np.deg2rad(cfg.he_cost_max_deg))
        lost_fov = abs(m["alpha"]) >= self.alpha_max
        lost_line = abs(m["ct"]) >= self.rho
        # akhir lintasan: stiker terakhir sudah lewat zona buta (~0.17 m di depan poros) -> lock hilang wajar
        at_end = self.path.s[m["idx"]] >= self.dash_s[-1] - 0.25 if len(self.dash_s) else True
        lost_lock = c.obs_mode == "detector" and self.lost >= c.lost_frames_stop
        reached = bool(m["idx"] >= self.path.n - 2 or (lost_lock and at_end))
        # "resume": lock hilang >= 8 frame hanya menghentikan mobil; gagal bila diam lebih dari stop_fail_s
        lock_fail = (self.stopped and self.stop_time > c.stop_fail_s) if resume else lost_lock
        failed = (lost_line or (lost_fov and cfg.terminate_on_fov_loss) or (lock_fail and not at_end))
        terminated = bool(reached or failed)
        if failed:
            if cfg.fail_penalty_per_step is None:
                rwd -= cfg.fail_penalty
            else:                                           # opt4: penalti sebanding sisa langkah (cost TIDAK diubah)
                s_now = float(self.path.s[m["idx"]])
                self.fail_n_rem = max(0.0, float(self.path.s[-1]) - s_now) / max(self.v_ss * self.dt, 1e-9)
                rwd -= cfg.fail_penalty_per_step * self.fail_n_rem
            cost += cfg.c_term
        truncated = self.k >= cfg.max_steps and not terminated
        info = self._info(cost, cost_e, cost_he)
        info.update(reached=reached, lost_fov=lost_fov, lost_line=lost_line, lost_lock=lost_lock, failed=failed)
        return self._make_obs(), float(rwd), terminated, truncated, info

    def measured(self):
        """Untuk Stanley lama (FovPathEnv): pengukuran dari detektor bila obs_mode="detector"."""
        if self.cfg.car.obs_mode == "detector":
            return dict(psi=self.lane.he, ct=self.lane.cte, alpha=0.0, v=self.v)
        return super().measured()


class PiStanley:
    """Stanley persis stanley_field.py (mode local): bila lock ada, v_ref = speed_profile(cte, he) dan
    delta = stanley_steer(cte, he, v_ref, k, k_soft, heading_gain); bila tidak, tahan state RateLimiter.
    Kecepatan fisik mobil TIDAK dipakai di rumus (sama seperti di Pi)."""

    def __init__(self, pi_cfg=None, **override):
        self.c = dict(pi_cfg or {})
        self.c.update(override)
        self.pi = pi_controllers()

    def __call__(self, env):
        ln = env.lane
        if not ln.has_lock:
            return env.steer_rl.y
        c = dict(env.cfg.car.pi_controller)
        c.update(self.c)
        v_ref = self.pi.speed_profile(ln.cte, ln.he, c)
        return self.pi.stanley_steer(ln.cte, ln.he, v_ref, c["k"], c["k_soft"], c["heading_gain"])


LOG_KEYS = ["x", "y", "theta", "ct", "psi", "alpha", "delta", "s", "has_lock", "cte_meas", "he_meas",
            "lat_rho_meas", "n_dashes", "delta_sent", "delta_phys", "v", "t", "lost", "steer_rl",
            "cte_det0", "he_det0", "alpha_det0", "lock_det0", "stopped"]


def run_car_episode(env, controller, seed=0, max_steps=None):
    """controller: PiStanley / objek dengan __call__(env) -> delta, atau RLPolicy (aksi dari observasi).
    Log berisi juga delta_cmd (perintah kontroler sebelum RateLimiter)."""
    obs, info = env.reset(seed=seed)
    log = {k: [info[k]] for k in LOG_KEYS}
    log["delta_cmd"] = [np.nan]
    done, n = False, 0
    while not done:
        if hasattr(controller, "act"):
            cmd = env.rl_command(controller.act(obs)[0], getattr(controller, "act_filter_beta", None))
        else:
            cmd = float(controller(env))
        obs, r, term, trunc, info = env.step_delta(cmd)
        for k in LOG_KEYS:
            log[k].append(info[k])
        log["delta_cmd"].append(cmd)
        done = term or trunc
        n += 1
        if max_steps is not None and n >= max_steps:
            break
    out = {k: np.array(v, dtype=float) for k, v in log.items()}
    out.update(reached=bool(info.get("reached", False)), failed=bool(info.get("failed", False)),
               lost_lock=bool(info.get("lost_lock", False)), steps=n)
    return out

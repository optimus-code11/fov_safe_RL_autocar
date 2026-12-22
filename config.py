"""Konfigurasi simulasi.

Preset "paper" mengikuti kode MATLAB paper (stanley_rho_fov_clbf_barrier_frontState.m),
kecuali delta_max = 40 deg (sesuai teks paper; kode MATLAB memakai 90 deg).
Preset "toy" adalah TEBAKAN AWAL untuk mobil mainan -> ganti dengan hasil pengukuran.
"""
from dataclasses import dataclass, field, replace
import numpy as np

PAPER_WAYPOINTS = np.array([[0, 0], [15, 0], [30, 5], [45, -20], [60, -5], [80, 0]], dtype=float)


@dataclass
class VehicleConfig:
    L: float = 2.7                      # wheelbase [m]
    dt: float = 0.05                    # periode sampling [s]
    v: float = 10.0                     # kecepatan nominal [m/s]
    delta_max: float = np.deg2rad(40)   # batas steering [rad]
    delta_rate_max: float = np.deg2rad(360)  # batas laju servo [rad/s]
    rho: float = 4.0                    # jarak look-ahead [m]
    fov_deg: float = 66.0               # FOV penuh kamera [deg]; alpha_bar = fov/2
    delay_steps: int = 0                # delay kamera->aktuator [langkah]
    path_scale: float = 1.0             # skala waypoint (1 = path paper)
    goal_tol: float = 0.75              # toleransi berhenti di goal [m] (dikali path_scale)

    @property
    def alpha_max(self) -> float:
        return np.deg2rad(self.fov_deg / 2)


@dataclass
class EnvConfig:
    vehicle: VehicleConfig = field(default_factory=VehicleConfig)
    # --- reward (Bagian 3.3 dokumen) ---
    w_psi: float = 1.0
    w_alpha: float = 1.0
    w_e: float = 0.5
    w_dact: float = 0.1
    w_prog: float = 1.0
    progress_mode: str = "arc"          # "arc": ds/(v dt) (v1, memberi insentif potong tikungan)
                                        # "cos_psi": cos(psi_err) (v2, netral terhadap offset di tikungan)
    fail_penalty: float = 5.0
    # opt4 (default MATI = perilaku lama): alive bonus b per langkah, dan penalti gagal sebanding sisa langkah.
    # fail_penalty_per_step = p -> saat gagal penalti = p x sisa langkah (MENGGANTIKAN fail_penalty), sisa langkah =
    # sisa panjang path / (v_ss dt) (laju maju nominal episode). Hanya car_env.CarEnv.
    alive_bonus: float = 0.0
    fail_penalty_per_step: float = None
    # normalisasi error di reward:
    #   "rho" (lama): w_e (ct/rho)^2 + w_psi psi^2
    #   "abs"       : w_e f(ct/e_ref) + w_psi f(psi/psi_ref), satuan absolut
    err_norm: str = "rho"
    e_ref: float = 0.03                 # [m]   (hanya err_norm="abs")
    psi_ref_deg: float = 10.0           # [deg] (hanya err_norm="abs")
    err_shape: str = "quad"             # f(x): "quad" = x^2 ; "lin_quad" = |x| + x^2 (gradien tidak hilang dekat 0)
    # versi observasi: 1 = 7 dimensi lama; 2 = + kappa_la/kappa_max (8 dimensi, antisipasi kelengkungan)
    obs_version: int = 1
    # --- cost (Bagian 3.4) ---
    cost_margin: float = 0.9            # c_k = 1 jika |alpha| >= margin * alpha_bar
    c_term: float = 20.0                # cost terminal saat garis hilang
    terminate_on_fov_loss: bool = True  # training: True; evaluasi: False (seperti simulasi paper)
    # cost kedua (CTE): c_e = 1[|ct| >= e_max] -> info["cost_e"]. None = nonaktif (cost_e selalu 0)
    e_max: float = None
    # --- sumber error untuk reward/cost (HANYA car_env.CarEnv; default "geo" = perilaku lama)
    #   "geo"      : error geometris sebenarnya (m["ct"], m["psi"], m["alpha"])
    #   "det_clean": keluaran detektor BERSIH (LaneFinish kedua pada stiker terlihat tanpa noise/spike):
    #                cte_det0, he_det0, alpha_det0 = asin(clip(lookahead_lat/rho)); ditahan saat lock bersih hilang
    #   "mix"      : (1 - err_mix) * geo + err_mix * det_clean
    err_source: str = "geo"
    err_mix: float = 0.5
    cte_cost_source: str = "geo"        # sumber |ct| untuk cost_e: "geo" | "det_clean"
    # cost HE (batasan ketiga, info["cost_he"]); None = nonaktif (cost_he selalu 0)
    #   "quad": c_he = (he_det0 / he_cost_ref)^2 per langkah ; "ind": c_he = 1[|he_det0| >= he_cost_max]
    he_cost_mode: str = None
    he_cost_ref_deg: float = 10.0
    he_cost_max_deg: float = 15.0
    # mode "buta": bila |alpha_sebenarnya| >= alpha_bar, pengukuran (psi, alpha, ct, psi_la) ditahan di
    # nilai valid terakhir, untuk observasi RL maupun measured() Stanley. False = perilaku lama
    blind_when_out_of_fov: bool = False
    max_steps: int = 600
    # --- distribusi awal & path acak ---
    random_path: bool = True
    init_ct_frac: float = 0.3           # |e_y0| <= frac * rho
    init_psi_deg: float = 15.0
    # --- domain randomization (Bagian 8.2) ---
    v_range: tuple = (0.6, 1.6)         # pengali v nominal
    L_rand: float = 0.0                 # +-fraksi
    delta_max_rand: float = 0.0
    rate_rand: tuple = (1.0, 1.0)
    delay_range: tuple = (0, 0)
    steer_offset_deg: float = 0.0
    obs_noise_alpha_deg: float = 0.3
    obs_noise_psi_deg: float = 0.3
    obs_noise_ct_frac: float = 0.005    # dikali rho
    obs_noise_kappa_frac: float = 0.05  # dikali kappa_max (hanya obs_version 2)
    # model mobil asli (car_env.CarEnv). None = perilaku lama (FovPathEnv biasa)
    car: "CarConfig" = None


@dataclass
class CarConfig:
    """Model mobil asli (run Pi 21 Nov 2026). Hanya dipakai car_env.CarEnv; lihat car_config()."""
    # --- kinematika
    kinematics: str = "front_axle"      # "front_axle": origin poros depan bergerak searah roda (theta+delta),
                                        #   dtheta = v sin(delta)/L (v = kecepatan titik poros depan)
                                        # "front_point": model paper/FovPathEnv (x += v cos th, dth = v tan(delta)/L)
    # --- kecepatan FISIK (terpisah dari v_ref di rumus Stanley = speed_profile Pi)
    v_ss: float = 0.110                 # [m/s] kecepatan tunak: fit encoder x skala VO (0.113) x c_v hasil validasi (0.976)
    v_t0: float = 0.49                  # [s] jeda armed -> roda mulai berputar
    v_tau: float = 2.08                 # [s] konstanta waktu ramp orde-1 (rata-rata 3 s pertama 0.038 m/s)
    v_fluct_std: float = 0.036          # [m/s] fluktuasi (proses OU) di sekitar ramp; std residu encoder x skala
    v_fluct_tau: float = 0.12           # [s] waktu korelasi fluktuasi (autokorelasi 0.56 pada 3 frame)
    v_scale_range: tuple = (1.0, 1.0)   # DR: pengali v_ss saat training
    v_range_abs: tuple = None           # DR: v_ss ~ U(a, b) [m/s] saat training (menggantikan v_scale_range)
    # --- path training (lintasan nyata TIDAK dipakai untuk training)
    train_min_radius: float = 0.4       # [m] R minimum path acak
    train_path_len: tuple = (3.0, 5.0)  # [m] panjang path acak (tanpa lead-in 0.3 m)
    train_min_radius_range: tuple = None  # DR: R_min path acak ~ U(a, b) per episode (None = train_min_radius tetap)
    train_min_radius_mix: tuple = None    # DR campuran: ((p1, (a1, b1)), (p2, (a2, b2)), ...) -> R_min ~ U(a_i, b_i) dgn peluang p_i
                                          #   (mengalahkan train_min_radius_range; None = tidak dipakai)
    train_scurve_prob: float = 0.0        # peluang path S-curve (car_model.s_curve_path) per episode training;
                                          #   0 = tidak ada bilangan acak tambahan (perilaku lama)
    train_arc_k_frac: float = None        # |kappa| busur ~ U(frac * 1/R_min, 1/R_min) (None = U(0.3, 1/R_min), perilaku lama)
    # --- kontroler Pi (untuk Stanley "persis seperti di mobil" dan v_ref)
    pi_controller: dict = field(default_factory=lambda: dict(
        k=1.0, k_soft=0.1, heading_gain=1.0, v_max_mps=0.3, v_min_mps=0.12, slow_cte_gain=4.0, slow_he_gain=1.0))
    # --- aktuator: RateLimiter Pi (state TIDAK disaturasi) -> saturasi delta_max -> delay -> gain asimetris + offset
    steer_rate_deg_s: float = 200.0
    actuator_delay: int = 2             # [langkah] TIDAK teridentifikasi dari run ini (J berubah < 0.07 untuk d 0..4);
                                        #   2 = nilai tengah -> latih dengan DR act_delay_range (1, 3)
    g_left: float = 0.554               # [FIT] delta_nyata = g_left * delta (delta > 0); model servo linier
    g_right: float = 1.662              # [FIT] = 3 x g_left (rasio servo_us_per_deg kanan/kiri = 6.0/2.0 di config Pi)
    wheel_offset_deg: float = 0.0       # offset sudut roda [deg]
    hold_on_lost: bool = True           # saat lock hilang perintah = state RateLimiter (seperti stanley_field.py)
    # filter orde-1 pada perintah setir PPO-L (HANYA aksi RL, bukan Stanley; ikut di deploy/rl_steer.py lewat .npz):
    #   delta_cmd = delta_prev + beta * (a * delta_max - delta_prev), delta_prev = perintah akhir langkah sebelumnya
    #   (setelah "tahan saat lock hilang", = a_prev * delta_max). 0 = MATI (perilaku lama)
    act_filter_beta: float = 0.0
    # --- pengukuran
    obs_mode: str = "detector"          # "detector": tiruan LaneDetector dari stiker | "geometric": FovPathEnv lama
    dash_length: float = 0.058          # [m]
    dash_width: float = 0.015           # [m] (config Pi) -> filter aspek >= 1.5 => panjang terlihat >= 2.25 cm
    dash_period: float = 0.0854         # [m]
    min_aspect: float = 1.5             # lane.min_aspect di config Pi
    min_area_ratio: float = 0.10        # lane.min_area_ratio (dikali dash_length x dash_width config Pi 6 x 1.5 cm)
    cfg_dash_length: float = 0.06       # lane.dash_length_m di config Pi (hanya untuk filter luas)
    max_jump_m: float = 0.10
    lost_frames_stop: int = 8
    # perilaku saat lock hilang >= lost_frames_stop: "fail" = episode gagal (perilaku lama);
    # "resume" = seperti stanley_field.py (go = lost < 8): mobil diam (v = 0, setir ditahan), jalan lagi saat lock
    # kembali (ramp kecepatan diulang), reward progres 0 selama diam; GAGAL bila diam > stop_fail_s
    lost_mode: str = "fail"
    stop_fail_s: float = 3.0
    lane_offset_m: float = 0.0
    visibility: str = "camera"          # "camera": visible(X, Y) dari bev.yaml + K, D (+ crop BEV) | "none": semua terlihat
    # noise per stiker per frame (dikalibrasi dari residu log; lihat validate_car.py)
    # [FIT] residu sim vs log: CTE std 1.01/1.06 cm, p99 4.97/4.76 cm; HE std 2.58/2.58 deg, p99 11.6/13.1 deg
    noise_pos: float = 0.0              # [m] std posisi pusat (isotropik)
    noise_dir_deg: float = 4.0          # [deg] std arah sumbu stiker
    spike_prob: float = 0.05            # peluang per stiker per frame: kontur "rusak"
    spike_pos: float = 0.01             # [m] std posisi saat spike
    spike_dir_deg: float = 20.0         # [deg] std arah saat spike
    noise_scale_range: tuple = (1.0, 1.0)  # DR: pengali semua noise (juga peluang drop_* / jump_* di bawah)
    # --- noise kondisi nyata Des 2026 (noise_calib.py, results/car/noise_dec/; semua 0 = MATI = perilaku lama).
    # Bobot tikungan w = clip((|sudut geometris stiker terdekat thd mobil| - lo) / (hi - lo), 0, 1).
    curve_ang_lo_deg: float = 10.0
    curve_ang_hi_deg: float = 15.0
    # lock putus-sambung: peluang per frame sebuah burst dimulai = p0 + (p1 - p0) w; selama burst detektor tidak
    # melihat stiker (dashes kosong -> LaneFinish tanpa lock, last_cte tidak berubah, sama seperti HSV gagal di Pi)
    drop_p0: float = 0.0
    drop_p1: float = 0.0
    drop_len_pmf: tuple = (0.62, 0.15, 0.08, 0.0375, 0.0375, 0.0375, 0.0375)   # panjang burst 1..7 frame (log 9 Des)
    # lompatan garis: semua stiker terukur diputar sebesar J di sekitar stiker terdekat p1 selama jump_len frame
    # (log 9 Des: dCTE/dHE = -0.39 cm/deg = garis berputar di sekitar X ~ 0.22 m), |J| ~ U(jump_deg), tanda acak
    jump_p0: float = 0.0
    jump_p1: float = 0.0
    jump_deg: tuple = (12.0, 25.0)
    jump_len: tuple = (1, 3)
    bias_cte: float = 0.0               # [m] bias statis pengukuran (opsional; log: +0.011 di awal)
    bias_he_deg: float = 0.0            # [deg] (log: -2.8 di awal)
    # --- batas FOV untuk cost RL (alpha geometris di jarak rho). Visibilitas detektor tetap dari kamera.
    alpha_bar_cost_deg: float = 30.0    # data: +30.1 (kiri) / -32.6 (kanan) deg di rho = 0.40 m
    # cost FOV: "alpha" = 1[|alpha| >= cost_margin * alpha_bar] (FovPathEnv; lihat README tentang R = 0.4 m)
    #           "lock"  = 1[lock hilang pada frame ini] (kegagalan fisik di mobil = lock hilang >= 8 frame)
    fov_cost_mode: str = "alpha"
    # --- Opsi B (kenop yang bisa diatur di mobil; default MATI = perilaku lama)
    # ROI deteksi di frame kendaraan: stiker yang pusatnya di luar ROI diabaikan sebelum LaneFinish
    # (sama dengan lane.roi_* di patch deploy/lane_detector.py). None = tidak dibatasi.
    roi_y_half_m: float = None
    roi_x_min_m: float = None
    roi_x_max_m: float = None
    extra_delay_frames: int = 0         # delay buatan perintah setir [frame] (controller.extra_delay_frames di Pi)
    roi_choices: tuple = None           # DR: daftar (y_half, x_min, x_max) dipilih acak per episode (training)
    extra_delay_range: tuple = (0, 0)   # DR: delay buatan U{a..b} (training)
    # --- DR aktuator (training)
    act_delay_range: tuple = (0, 0)     # [langkah] DR delay
    g_range: tuple = (1.0, 1.0)         # pengali g_left & g_right (independen)
    wheel_offset_range_deg: float = 0.0
    dt_jitter: float = 0.0              # [s] std jitter periode loop (log: p95 35.6 ms vs 33.3)


VEHICLE_FIELDS = set(VehicleConfig.__dataclass_fields__)
CAR_FIELDS = set(CarConfig.__dataclass_fields__)
assert not CAR_FIELDS & (VEHICLE_FIELDS | set(EnvConfig.__dataclass_fields__)), "nama field CarConfig bentrok"


def _apply(base: EnvConfig, kw: dict) -> EnvConfig:
    """Override field EnvConfig; kunci yang merupakan field VehicleConfig (mis. rho) diterapkan ke kendaraan,
    kunci field CarConfig diterapkan ke base.car (hanya bila preset punya model mobil)."""
    veh_kw = {k: v for k, v in kw.items() if k in VEHICLE_FIELDS}
    car_kw = {k: v for k, v in kw.items() if k in CAR_FIELDS}
    env_kw = {k: v for k, v in kw.items() if k not in VEHICLE_FIELDS and k not in car_kw}
    if veh_kw:
        env_kw["vehicle"] = replace(base.vehicle, **veh_kw)
    if car_kw:
        if base.car is None:
            raise ValueError(f"Opsi mobil {sorted(car_kw)} hanya untuk preset dengan model mobil (car)")
        env_kw["car"] = replace(base.car, **car_kw)
    return replace(base, **env_kw)


def paper_config(**kw) -> EnvConfig:
    return _apply(EnvConfig(vehicle=VehicleConfig()), kw)


def toy_config(**kw) -> EnvConfig:
    """Mobil RC dengan servo steering. HANYA L yang sudah diukur (13,5 cm); sisanya TEBAKAN -> ganti!"""
    veh = VehicleConfig(
        L=0.135,                          # [TERUKUR] wheelbase 13,5 cm
        dt=1 / 30,                        # [TEBAKAN] periode loop kamera->PWM (30 Hz)
        v=0.6,                            # [TEBAKAN] kecepatan nyata [m/s]
        delta_max=np.deg2rad(25),         # [TEBAKAN] sudut steering maks (pakai sisi terkecil kiri/kanan)
        delta_rate_max=np.deg2rad(300),   # [TEBAKAN] laju servo [rad/s] (servo RC ~0.1 s/60 deg -> ~600 deg/s tanpa beban)
        rho=0.35,                         # [TEBAKAN] jarak look-ahead [m] (harus di area lantai yang terlihat kamera)
        fov_deg=62.0,                     # [TEBAKAN] FOV efektif di jarak rho (2 x alpha_bar)
        delay_steps=2,                    # [TEBAKAN] latensi total / dt
        path_scale=0.1,                   # path paper diperkecil 10x (8 m x 2,5 m)
        goal_tol=0.75)
    base = EnvConfig(vehicle=veh, w_alpha=0.2, w_e=2.0, progress_mode="cos_psi",   # reward v2
                     w_dact=3.0,                     # kehalusan steering: 0.1 -> limit cycle +-25 deg di 30 Hz
                     v_range=(0.7, 1.4), L_rand=0.05, delta_max_rand=0.1,
                     rate_rand=(0.7, 1.3), delay_range=(1, 3), steer_offset_deg=1.0,
                     obs_noise_alpha_deg=1.5, obs_noise_psi_deg=1.5, obs_noise_ct_frac=0.03,
                     max_steps=1500)
    return _apply(base, kw)


def car_config(**kw) -> EnvConfig:
    """Mobil asli (run Pi 21 Nov 2026, data/real). WAJIB dipakai lewat car_env.CarEnv / make_env.
    Sumber angka: README.md bagian "Preset car" dan results/car/validation/fit.json."""
    veh = VehicleConfig(
        L=0.135,                          # [TERUKUR] wheelbase (config Pi 0.145 salah)
        dt=1 / 30,                        # [LOG] dt median 33.3 ms, p95 35.6 ms
        v=0.110,                          # [FIT] kecepatan fisik tunak (= CarConfig.v_ss)
        delta_max=np.deg2rad(25),         # [CONFIG PI] vehicle.max_steer_deg
        delta_rate_max=np.deg2rad(200),   # [CONFIG PI] controller.steer_rate_deg_s (RateLimiter software)
        rho=0.40,                         # [CONFIG PI] controller.blf.rho_m
        fov_deg=60.0,                     # cost FOV: alpha_bar = 30 deg (sisi kiri terukur +30.1, kanan -32.6)
        delay_steps=0,                    # delay mobil ada di CarConfig.actuator_delay
        path_scale=0.1,                   # tidak dipakai CarEnv (path acak mobil: car_model.random_car_path)
        goal_tol=0.75)
    base = EnvConfig(vehicle=veh, w_alpha=0.2, w_e=2.0, progress_mode="cos_psi", w_dact=3.0,
                     v_range=(1.0, 1.0), L_rand=0.0, delta_max_rand=0.0, rate_rand=(1.0, 1.0),
                     delay_range=(0, 0), steer_offset_deg=0.0,
                     obs_noise_alpha_deg=0.0, obs_noise_psi_deg=0.0, obs_noise_ct_frac=0.0, obs_noise_kappa_frac=0.0,
                     max_steps=3000, car=CarConfig(),
                     # gagal fisik di mobil = lock hilang >= 8 frame (CarEnv). |alpha| >= alpha_bar hanya cost, bukan
                     # terminasi: di R = 0.4 m, alpha geometris = asin(rho/2R) = 30 deg = alpha_bar dengan sendirinya
                     terminate_on_fov_loss=False)
    return _apply(base, kw)


def car_train_config(**kw) -> EnvConfig:
    """Training PPO-L untuk mobil asli: preset car + observasi v3 (hanya keluaran detektor) + domain randomization
    di sekitar parameter hasil fit (README "Training PPO-L preset car")."""
    base = car_config()
    base = replace(base, obs_version=3, init_ct_frac=0.1, init_psi_deg=10.0, max_steps=3000,
                   car=replace(base.car,
                               act_delay_range=(1, 3),          # d = 2 +- 1
                               g_range=(0.85, 1.15),            # g_L, g_R +-15 % (independen)
                               v_range_abs=(0.08, 0.30),        # kecepatan fisik (antisipasi rpm_min diperbaiki)
                               noise_scale_range=(0.5, 2.0),    # noise detektor x0.5-2
                               dt_jitter=0.0018,                # std dt di log 1.85 ms
                               fov_cost_mode="lock"))           # cost FOV = frame tanpa lock (lihat README)
    return _apply(base, kw)


# --- Opsi B: randomisasi kenop mobil (ROI deteksi, delay buatan, kecepatan) di path acak R >= 0.33 m
ROI_B = ((None, None, None), (0.25, None, None), (0.15, None, None), (0.10, None, None), (None, None, 0.60),
         (None, None, 0.45))                                        # penuh, |Y|<=0.25/0.15/0.10, X<=0.60/0.45
ROI_B_EXT = ROI_B + ((0.06, None, None), (0.04, None, None), (None, 0.25, None), (None, 0.35, None))  # + ROI ketat
TRAIN_B = dict(roi_choices=ROI_B, extra_delay_range=(0, 2), v_range_abs=(0.08, 0.35), train_min_radius=0.33,
               dash_period=0.0855)
TRAIN_B_EXT = dict(TRAIN_B, roi_choices=ROI_B_EXT)


def car_B_config(**kw) -> EnvConfig:
    """Opsi B (spesifikasi): car_train + DR ROI {penuh .. |Y|<=0.10, X<=0.45}, v 0.08-0.35, delay buatan 0-2, R >= 0.33."""
    return _apply(car_train_config(**TRAIN_B), kw)


def car_B_ext_config(**kw) -> EnvConfig:
    """Opsi B pelengkap: seperti car_B + ROI ketat (|Y|<=0.06/0.04, X>=0.25/0.35) yang benar-benar membatasi visibilitas."""
    return _apply(car_train_config(**TRAIN_B_EXT), kw)


# --- Final (tugas): distribusi training mendekati kondisi nyata; lintasan nyata TIDAK dipakai untuk training
TRAIN_FINAL = dict(train_min_radius_range=(0.5, 1.5), train_path_len=(2.5, 4.0),   # path acak berstiker
                   v_range_abs=(0.09, 0.15),          # v_real 0.11 +- ~0.03
                   noise_scale_range=(0.7, 1.5),      # noise detektor x0.7-1.5
                   act_delay_range=(1, 3),            # delay nominal 2 +- 1
                   g_range=(0.9, 1.1),                # gain setir +-10 %
                   dash_period=0.0855)


def car_final_config(**kw) -> EnvConfig:
    """Tugas akhir: car_train + DR mendekati kondisi nyata (R_min 0.5-1.5 m, panjang 2.5-4 m, v 0.09-0.15,
    noise x0.7-1.5, delay 2 +- 1, gain +-10 %). Tanpa ROI, tanpa delay buatan."""
    return _apply(car_train_config(**TRAIN_FINAL), kw)


# --- Final HE: seperti car_final, tetapi tikungan tajam (mirip lintasan nyata R_min 0.50 m) diperbanyak
# R_min yang DITARIK hanya batas |kappa|; perataan 0.15 m menurunkan puncak. Setelan ini memberi R_min NYATA per path
# (600 path): 60 % di 0.5-0.8 m, 38 % di 0.8-1.5 m, 3 % >= 1.5 m (lihat results/car/final_he/distribution.md).
TRAIN_HE = dict(TRAIN_FINAL, train_min_radius_mix=((0.7, (0.5, 0.8)), (0.3, (0.8, 1.5))),
                train_arc_k_frac=0.8)          # busur |kappa| ~ U(0.8/R_min, 1/R_min)


def car_he_config(**kw) -> EnvConfig:
    """car_final + tikungan tajam diperbanyak: R_min nyata per path 60 % di 0.5-0.8 m, 40 % di 0.8-1.5 m."""
    return _apply(car_train_config(**TRAIN_HE), kw)


# --- Opt: distribusi "mirip lintasan nyata" = campuran S-curve (lurus 0.2-0.5 -> R 0.8-1.2 -> R 0.5-0.8 berlawanan ->
# lurus 0.5-0.9, panjang 2.5-3.5 m) 50 % + path acak car_final 50 %; DR lain = car_final
TRAIN_OPT = dict(TRAIN_FINAL, train_scurve_prob=0.5)


def car_opt_config(**kw) -> EnvConfig:
    """Optimasi CTE+HE: car_final + 50 % path S-curve mirip lintasan nyata (lintasan nyata sendiri TIDAK dipakai)."""
    return _apply(car_train_config(**TRAIN_OPT), kw)


# --- Noise kondisi nyata Des 2026 (noise_calib.py, results/car/noise_dec/noise_report.md): car_opt + lock putus-sambung dan
# lompatan garis di tikungan, dikalibrasi dengan Stanley k = 1 pada log 9 Des (cahaya redup). Noise putih per stiker lama
# sudah setara log (sd dHE 3.3 vs 2.5-3.2 deg/frame) dan tidak diubah. DR noise diperlebar ke bawah (x0.5) agar
# mencakup kondisi cahaya baik 7 Des.
NOISE_DEC = dict(drop_p0=0.018, drop_p1=0.18, jump_p1=0.05)
TRAIN_N2 = dict(TRAIN_OPT, noise_scale_range=(0.5, 1.5), **NOISE_DEC)


def car_n2_config(**kw) -> EnvConfig:
    """car_opt + noise kondisi nyata Des 2026 (lock putus-sambung & lompatan HE di tikungan), DR noise x0.5-1.5."""
    return _apply(car_train_config(**TRAIN_N2), kw)


# car_n3 = car_n2 + lock hilang >= 8 frame seperti Pi: berhenti lalu jalan lagi; gagal bila diam > 3 s
TRAIN_N3 = dict(TRAIN_N2, lost_mode="resume", stop_fail_s=3.0)


def car_n3_config(**kw) -> EnvConfig:
    """car_n2 + semantik Pi untuk lock hilang >= 8 frame (diam, jalan lagi saat lock kembali, gagal bila diam > 3 s)."""
    return _apply(car_train_config(**TRAIN_N3), kw)


# car_n4 = car_n3 + perbaikan insentif "menyerah" Opt3 (results/car/opt4/calib.json, validasi car_n4 150 path seed 101000+):
# alive bonus b = 1 - r_Stanley (reward training per langkah Stanley k=1 -> +1), penalti gagal = (b + |r_Stanley|) x sisa langkah.
# Nilai preset = w_dact 100 (r = -7.0710); w_dact 200 (r = -7.3547): b 8.3547, p 15.7094 diberikan lewat CLI training.
# Dinamika, noise, path, dan cost = car_n3.
N4_KNOBS = dict(alive_bonus=8.071, fail_penalty_per_step=15.142)


def car_n4_config(**kw) -> EnvConfig:
    """car_n3 + alive bonus b per langkah + penalti gagal sebanding sisa langkah (cost tidak diubah)."""
    return _apply(car_train_config(**TRAIN_N3, **N4_KNOBS), kw)


PRESETS = {"paper": paper_config, "toy": toy_config, "car": car_config, "car_train": car_train_config,
           "car_B": car_B_config, "car_B_ext": car_B_ext_config, "car_final": car_final_config, "car_he": car_he_config,
           "car_opt": car_opt_config, "car_n2": car_n2_config, "car_n3": car_n3_config, "car_n4": car_n4_config}

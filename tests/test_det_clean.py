"""Uji sinyal detektor bersih (car_env.CarEnv: cte_det0, he_det0, alpha_det0) dan opsi err_source / cost HE.

  python tests/test_det_clean.py

1. Noise nol (noise_pos = noise_dir = spike = 0): det_clean == cte_meas / he_meas di setiap langkah yang lock.
2. Dengan noise: det_clean != meas (sinyal memang berbeda), tetapi lintasan dan pengukuran ber-noise TIDAK berubah
   oleh opsi baru (err_source / cte_cost_source / he_cost_mode hanya mengubah reward & cost, aliran RNG sama).
3. err_source = det_clean: reward dihitung ulang dari cte_det0/he_det0/alpha_det0 cocok dengan reward env.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from car_env import CarEnv, PiStanley  # noqa: E402
from config import PRESETS  # noqa: E402

NO_NOISE = dict(noise_pos=0.0, noise_dir_deg=0.0, spike_prob=0.0)


def rollout(cfg, seed, n=None):
    env = CarEnv(cfg)
    ctl = PiStanley(k=1.0)
    obs, info = env.reset(seed=seed)
    rows, done = [info], False
    while not done:
        obs, r, te, tr, info = env.step_delta(float(ctl(env)))
        info = dict(info, reward=r)
        rows.append(info)
        done = te or tr or (n is not None and len(rows) > n)
    return rows


def test_noise_zero_equal():
    n_lock = 0
    for seed in range(6):
        cfg = PRESETS["car_final"](**NO_NOISE, noise_scale_range=(1.0, 1.0))
        for x in rollout(cfg, 1000 + seed):
            if x["has_lock"]:
                n_lock += 1
                assert x["lock_det0"], "lock ber-noise ada, lock bersih tidak"
                assert abs(x["cte_det0"] - x["cte_meas"]) < 1e-12, (x["cte_det0"], x["cte_meas"])
                assert abs(x["he_det0"] - x["he_meas"]) < 1e-12, (x["he_det0"], x["he_meas"])
    print(f"[ok] noise nol: det_clean == meas di {n_lock} langkah lock")


def test_options_do_not_change_trajectory():
    base = rollout(PRESETS["car_final"](), 7)
    new = rollout(PRESETS["car_final"](err_source="det_clean", cte_cost_source="det_clean", he_cost_mode="quad",
                                       e_max=0.04), 7)
    assert len(base) == len(new)
    for a, b in zip(base, new):
        for k in ("x", "y", "theta", "cte_meas", "he_meas", "has_lock", "delta_sent", "cte_det0", "he_det0"):
            assert a[k] == b[k], k
    diff = np.mean([abs(x["he_det0"] - x["he_meas"]) for x in base if x["has_lock"]])
    assert diff > 1e-3, "dengan noise, det_clean seharusnya berbeda dari meas"
    print(f"[ok] opsi baru tidak mengubah lintasan/pengukuran ({len(base)} langkah); |he_det0 - he_meas| rata-rata "
          f"{np.degrees(diff):.2f} deg")


def test_reward_det_clean():
    cfg = PRESETS["car_final"](err_source="det_clean", err_norm="abs", w_psi=1.0, w_alpha=1.0, w_e=2.0, w_dact=0.0,
                               he_cost_mode="quad", he_cost_ref_deg=10.0)
    rows = rollout(cfg, 11, n=300)
    env = CarEnv(cfg)
    for x in rows[1:]:
        if x.get("failed"):
            continue
        exp = (-cfg.w_psi * (x["he_det0"] / np.deg2rad(cfg.psi_ref_deg)) ** 2
               - cfg.w_alpha * (x["alpha_det0"] / np.deg2rad(cfg.car.alpha_bar_cost_deg)) ** 2
               - cfg.w_e * (x["cte_det0"] / cfg.e_ref) ** 2 + cfg.w_prog * np.cos(x["psi"]))
        assert abs(exp - x["reward"]) < 1e-9, (exp, x["reward"])
        assert abs(x["cost_he"] - (x["he_det0"] / np.deg2rad(10.0)) ** 2) < 1e-12
    del env
    print(f"[ok] reward det_clean & cost_he cocok ({len(rows) - 1} langkah)")


if __name__ == "__main__":
    test_noise_zero_equal()
    test_options_do_not_change_trajectory()
    test_reward_det_clean()
    print("semua uji lulus")

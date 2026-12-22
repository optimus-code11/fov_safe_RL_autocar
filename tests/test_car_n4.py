"""Uji kenop car_n4 (alive bonus, penalti gagal sebanding sisa langkah):

  python tests/test_car_n4.py --make-ref   # SEKALI, dengan kode SEBELUM kenop ditambahkan -> tests/data/ref_n4_default.json
  python tests/test_car_n4.py              # cek: preset lama identik bit demi bit + kenop car_n4 bekerja sesuai rumus

Episode acuan: reward, cost, observasi per langkah (hash SHA-256 dari float64) untuk preset lama dengan kenop default.
"""
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.chdir(HERE)
REF = os.path.join(HERE, "tests", "data", "ref_n4_default.json")
OPT3_CK = "runs/car_n3_cs1_wd200_s1/val_best.pt"
REWARD_KEYS = ("w_alpha", "w_dact", "err_norm", "e_ref", "psi_ref_deg", "err_source", "w_psi", "w_e")


def _reward_over(ck):
    import torch
    ov = torch.load(ck, map_location="cpu", weights_only=False).get("cfg_overrides") or {}
    return {k: ov[k] for k in REWARD_KEYS if k in ov}


def episode(preset, ctl_spec, seed, over=None, real=False):
    from car_env import CarEnv, PiStanley
    from config import PRESETS
    from controllers import RLPolicy
    over = dict(over or {})
    if real:
        from optionB import TRACK, scen_kw
        from validate_car import real_track_env
        env = real_track_env(PRESETS[preset](**scen_kw("penuh", 0), **over), track_mode=TRACK, v_override=0.11)
    else:
        env = CarEnv(PRESETS[preset](**over))
    ctl = PiStanley(k=1.0) if ctl_spec == "stanley" else RLPolicy(ctl_spec)
    obs, info = env.reset(seed=seed)
    R, C, O = [], [], [obs]
    done = False
    while not done:
        if hasattr(ctl, "act"):
            cmd = env.rl_command(ctl.act(obs)[0], getattr(ctl, "act_filter_beta", None))
        else:
            cmd = float(ctl(env))
        obs, r, te, tr, info = env.step_delta(cmd)
        R.append(r)
        C.append(info["cost"])
        O.append(obs)
        done = te or tr
    h = lambda a: hashlib.sha256(np.ascontiguousarray(np.asarray(a, dtype=np.float64)).tobytes()).hexdigest()
    return dict(steps=len(R), R_sum=float(np.sum(R)), C_sum=float(np.sum(C)), failed=bool(info.get("failed", False)),
                reached=bool(info.get("reached", False)), h_R=h(R), h_C=h(C), h_O=h(np.array(O))), env, np.array(R)


def cases():
    over_rl = _reward_over(OPT3_CK)
    return [("car_n3 Stanley reward preset", "car_n3", "stanley", 99_000, {}, False),
            ("car_n3 Stanley reward training opt3", "car_n3", "stanley", 99_001, over_rl, False),
            ("car_n3 Stanley gagal (seed 70071, costs_car_n3)", "car_n3", "stanley", 70_071, over_rl, False),
            ("car_n3 PPO-L opt3 cs1_wd200_s1", "car_n3", OPT3_CK, 99_002, over_rl, False),
            ("car_opt Stanley", "car_opt", "stanley", 98_000, {}, False),
            ("car (lintasan nyata) Stanley", "car", "stanley", 0, {}, True),
            ("car_train (lintasan nyata) PPO-L opt3", "car_train", OPT3_CK, 0, over_rl, True)]


def make_ref():
    out = {}
    for name, preset, ctl, seed, over, real in cases():
        out[name] = episode(preset, ctl, seed, over, real)[0]
        print(name, {k: v for k, v in out[name].items() if not k.startswith("h_")})
    os.makedirs(os.path.dirname(REF), exist_ok=True)
    json.dump(out, open(REF, "w"), indent=1)
    print("->", REF)


def test_default_identical():
    ref = json.load(open(REF))
    for name, preset, ctl, seed, over, real in cases():
        got = episode(preset, ctl, seed, over, real)[0]
        assert got == ref[name], (name, got, ref[name])
    print(f"[OK] {len(ref)} episode preset lama identik bit demi bit (reward, cost, observasi) dengan kode sebelum kenop car_n4")


def test_knobs():
    """car_n4: reward = reward car_n3 + b per langkah; saat gagal, penalti tetap diganti p x sisa langkah."""
    from config import PRESETS
    over = _reward_over(OPT3_CK)
    for seed in (70_071, 99_002):
        r3, env3, R3 = episode("car_n3", "stanley", seed, over)
        r4, env4, R4 = episode("car_n4", "stanley", seed, over)
        c4 = PRESETS["car_n4"](**over)
        b, p = c4.alive_bonus, c4.fail_penalty_per_step
        assert r3["steps"] == r4["steps"] and r3["h_C"] == r4["h_C"] and r3["h_O"] == r4["h_O"], "dinamika/cost/obs berubah"
        d = R4 - R3
        if r4["failed"]:
            assert np.allclose(d[:-1], b, atol=1e-9)
            n_rem = env4.fail_n_rem
            assert abs(d[-1] - (b + PRESETS["car_n3"](**over).fail_penalty - p * n_rem)) < 1e-6, (d[-1], n_rem)
            print(f"[OK] seed {seed}: gagal, selisih reward akhir = b + 5 - p x {n_rem:.1f} sisa langkah")
        else:
            assert np.allclose(d, b, atol=1e-9)
            print(f"[OK] seed {seed}: selesai, reward car_n4 = car_n3 + b ({b:.4f}) di setiap langkah")


if __name__ == "__main__":
    if "--make-ref" in sys.argv:
        make_ref()
    else:
        test_default_identical()
        test_knobs()

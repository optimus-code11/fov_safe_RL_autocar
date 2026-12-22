"""PPO-Lagrangian (single file), mengikuti Bagian 5-6 dokumen penurunan.

Contoh:
  python ppo_lagrangian.py --preset paper --total-steps 1500000 --out runs/paper
  python ppo_lagrangian.py --preset toy   --total-steps 2000000 --out runs/toy

Opsi tambahan (default = perilaku lama):
  --e-max 0.04 --cost-limit-e 20       cost kedua c_e = 1[|ct| >= e_max] dengan multiplier lambda_e sendiri
  --no-fov-terminate --blind           episode lanjut saat garis keluar FOV, pengukuran ditahan (mode buta)
  --c-term X --fail-penalty Y          cost terminal / penalti gagal
  --lambda-mode pid --kp --ki --kd     PID-Lagrangian (Stooke dkk., 2020) untuk lambda dan lambda_e
  --err-source det_clean               (preset car) reward dari detektor bersih, bukan error geometris
  --he-cost-mode quad --cost-limit-he  cost ketiga c_he = (he_det0/ref)^2 (atau ind: 1[|he_det0| >= he_max]) dengan
                                       critic, GAE, lambda_he (PID sendiri: --kp-he/--ki-he/--kd-he) sendiri;
                                       advantage (A_R - sum_i lam_i A_i) / (1 + sum_i lam_i)
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from config import PRESETS
from car_env import make_env
from fov_env import obs_mirror, obs_version_from_dim


def mlp(i, o, h=64, std=np.sqrt(2)):
    def layer(a, b, s):
        l = nn.Linear(a, b)
        nn.init.orthogonal_(l.weight, s)
        nn.init.zeros_(l.bias)
        return l
    return nn.Sequential(layer(i, h, std), nn.Tanh(), layer(h, h, std), nn.Tanh(), layer(h, o, 1.0 if o == 1 else 0.01))


# Cermin kiri-kanan: semua besaran lateral berganti tanda, kecepatan tidak (obs_version 1; v2: lihat obs_mirror).
MIRROR = torch.tensor([-1, -1, -1, -1, -1, -1, 1], dtype=torch.float32)


class SymmetricMean(nn.Module):
    """mu(o) = (f(o) - f(M o)) / 2  ->  mu(M o) = -mu(o), sehingga mu(0) = 0 dan respons kiri = kanan."""

    def __init__(self, net, mirror=MIRROR):
        super().__init__()
        self.net = net
        # non-persistent: tidak masuk state_dict -> checkpoint lama tetap bisa di-load
        self.register_buffer("mirror", torch.as_tensor(mirror, dtype=torch.float32), persistent=False)

    def forward(self, o):
        return 0.5 * (self.net(o) - self.net(o * self.mirror))


class Agent(nn.Module):
    def __init__(self, obs_dim, act_dim, symmetric=False, cost_e=False, cost_he=False):
        super().__init__()
        net = mlp(obs_dim, act_dim)
        net[-1].weight.data.mul_(0.01 / 1.0)               # aksi awal ~0
        self.obs_version = obs_version_from_dim(obs_dim)
        self.actor_mean = SymmetricMean(net, obs_mirror(self.obs_version)) if symmetric else net
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.5))
        self.critic_r = mlp(obs_dim, 1)                     # V^R
        self.critic_c = mlp(obs_dim, 1)                     # V^C  (cost FOV)
        self.has_cost_e = cost_e
        if cost_e:                                          # hanya dibuat bila aktif -> checkpoint lama tetap bisa di-load
            self.critic_e = mlp(obs_dim, 1)                 # V^E  (cost CTE)
        self.has_cost_he = cost_he
        if cost_he:                                         # dibuat SETELAH critic lain -> inisialisasi lama tidak berubah
            self.critic_h = mlp(obs_dim, 1)                 # V^H  (cost HE)

    def value_he(self, obs):
        return self.critic_h(obs).squeeze(-1)

    def dist(self, obs):
        return torch.distributions.Normal(self.actor_mean(obs), self.log_std.exp())

    def values(self, obs):
        """(V^R, V^C, V^E); V^E = 0 bila cost CTE nonaktif."""
        vr, vc = self.critic_r(obs).squeeze(-1), self.critic_c(obs).squeeze(-1)
        ve = self.critic_e(obs).squeeze(-1) if self.has_cost_e else torch.zeros_like(vr)
        return vr, vc, ve


class Multiplier:
    """Lagrange multiplier.
    grad: lam <- max(0, lam + lr (J - d))                                  (Bagian 6.4, perilaku lama)
    pid : PID-Lagrangian (Stooke dkk., 2020) dengan err = J - d:
          I <- max(0, I + Ki err);  lam = max(0, Kp err + I + Kd (err - err_prev))
    """

    def __init__(self, mode, limit, init=0.0, lr=0.02, kp=0.0, ki=0.0, kd=0.0):
        self.mode, self.limit, self.lr, self.kp, self.ki, self.kd = mode, limit, lr, kp, ki, kd
        self.lam = float(init)
        self.I = float(init)
        self.prev_err = None

    def update(self, J):
        if J is None:
            return self.lam
        err = J - self.limit
        if self.mode == "grad":
            self.lam = max(0.0, self.lam + self.lr * err)
        else:
            self.I = max(0.0, self.I + self.ki * err)
            d = 0.0 if self.prev_err is None else err - self.prev_err
            self.lam = max(0.0, self.kp * err + self.I + self.kd * d)
        self.prev_err = err
        return self.lam


def gae(rew, val, next_val, done, gamma, lam):
    """GAE (Bagian 5.2). rew/val/done: [T, E]; next_val: [E]."""
    T = rew.shape[0]
    adv = torch.zeros_like(rew)
    last = torch.zeros_like(next_val)
    for t in reversed(range(T)):
        nv = next_val if t == T - 1 else val[t + 1]
        nonterm = 1.0 - done[t]
        delta = rew[t] + gamma * nv * nonterm - val[t]
        last = delta + gamma * lam * nonterm * last
        adv[t] = last
    return adv, adv + val


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--preset", default="paper", choices=list(PRESETS))
    p.add_argument("--total-steps", type=int, default=1_500_000)
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--rollout", type=int, default=512)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--minibatch", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gamma-c", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--target-kl", type=float, default=0.02)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--ent-coef", type=float, default=0.0)
    p.add_argument("--cost-limit", type=float, default=1.0)      # d
    p.add_argument("--lambda-lr", type=float, default=0.02)      # eta_lambda
    p.add_argument("--lambda-init", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--threads", type=int, default=max(1, os.cpu_count() or 1))
    p.add_argument("--symmetric", action="store_true", help="policy simetris kiri-kanan (tanpa bias)")
    p.add_argument("--w-alpha", type=float, default=None)
    p.add_argument("--w-e", type=float, default=None)
    p.add_argument("--w-dact", type=float, default=None, help="penalti perubahan aksi (kehalusan steering)")
    p.add_argument("--progress-mode", default=None, choices=["arc", "cos_psi"])
    # v2: cost terminal, terminasi FOV, mode buta
    p.add_argument("--c-term", type=float, default=None, help="cost terminal saat garis hilang (default preset: 20)")
    p.add_argument("--fail-penalty", type=float, default=None, help="penalti reward saat gagal (default preset: 5)")
    p.add_argument("--alive-bonus", type=float, default=None, help="(opt4, CarEnv) bonus reward per langkah b (default 0)")
    p.add_argument("--fail-penalty-per-step", type=float, default=None,
                   help="(opt4, CarEnv) penalti gagal = nilai ini x sisa langkah, menggantikan --fail-penalty (default mati)")
    p.add_argument("--no-fov-terminate", action="store_true",
                   help="episode tidak berhenti saat garis keluar FOV; pelanggaran hanya lewat cost")
    p.add_argument("--blind", action="store_true", help="blind_when_out_of_fov=True saat training")
    # v3 (D): normalisasi error di reward
    p.add_argument("--w-psi", type=float, default=None)
    p.add_argument("--err-norm", default=None, choices=["rho", "abs"])
    p.add_argument("--e-ref", type=float, default=None, help="[m] skala ct untuk err_norm=abs (default 0.03)")
    p.add_argument("--psi-ref-deg", type=float, default=None, help="[deg] skala psi untuk err_norm=abs (default 10)")
    p.add_argument("--err-shape", default=None, choices=["quad", "lin_quad"])
    # v3 (E, F): observasi & look-ahead
    p.add_argument("--obs-version", type=int, default=None, choices=[1, 2, 3])
    p.add_argument("--rho", type=float, default=None, help="jarak look-ahead [m] (mengubah parameter fisik kamera!)")
    # v2 (B): cost kedua CTE
    p.add_argument("--e-max", type=float, default=None, help="ambang CTE [m] untuk cost kedua (None = nonaktif)")
    p.add_argument("--cost-limit-e", type=float, default=20.0, help="d_e: langkah |ct|>=e_max yang diizinkan per episode")
    p.add_argument("--lambda-e-init", type=float, default=0.0)
    p.add_argument("--lambda-lr-e", type=float, default=None, help="eta untuk lambda_e (default = --lambda-lr)")
    # v2: PID-Lagrangian
    p.add_argument("--lambda-mode", default="grad", choices=["grad", "pid"])
    p.add_argument("--kp", type=float, default=0.05)
    p.add_argument("--ki", type=float, default=0.02)
    p.add_argument("--kd", type=float, default=0.0)
    # opt: sumber error reward/cost (hanya preset car) + cost HE ketiga (default MATI = perilaku lama)
    p.add_argument("--err-source", default=None, choices=["geo", "det_clean", "mix"],
                   help="error untuk reward: geometris (default) / detektor bersih / campuran")
    p.add_argument("--err-mix", type=float, default=None, help="bobot det_clean untuk err_source=mix (default 0.5)")
    p.add_argument("--cte-cost-source", default=None, choices=["geo", "det_clean"], help="sumber |ct| untuk cost_e")
    p.add_argument("--he-cost-mode", default=None, choices=["quad", "ind"],
                   help="cost HE: quad = (he_det0/ref)^2, ind = 1[|he_det0| >= he_max] (None = nonaktif)")
    p.add_argument("--he-cost-ref-deg", type=float, default=None)
    p.add_argument("--he-cost-max-deg", type=float, default=None)
    p.add_argument("--cost-limit-he", type=float, default=1.0,
                   help="d_he: batas J_he (lihat --he-j: rata-rata per langkah per episode, atau jumlah per episode)")
    p.add_argument("--he-j", default="mean", choices=["mean", "sum"],
                   help="J_he per episode = rata-rata c_he per langkah (default) atau jumlah")
    p.add_argument("--lambda-he-init", type=float, default=0.0)
    p.add_argument("--lambda-lr-he", type=float, default=None)
    p.add_argument("--kp-he", type=float, default=None, help="PID lambda_he (default = --kp)")
    p.add_argument("--ki-he", type=float, default=None)
    p.add_argument("--kd-he", type=float, default=None)
    # opt2: kehalusan (default MATI)
    p.add_argument("--caps-t", type=float, default=0.0,
                   help="CAPS temporal: bobot ||mu(o_t) - mu(o_{t+1})||^2 (pasangan berurutan rollout)")
    p.add_argument("--caps-s", type=float, default=0.0, help="CAPS spasial: bobot ||mu(o) - mu(o + eps)||^2")
    p.add_argument("--caps-sigma", type=float, nargs="+", default=[0.05],
                   help="std eps CAPS spasial (satuan observasi ternormalisasi): 1 nilai untuk semua komponen (perilaku lama) "
                        "atau 1 nilai per komponen observasi")
    p.add_argument("--act-filter-beta", type=float, default=None,
                   help="(preset car) filter orde-1 perintah setir: d = d_prev + beta (a d_max - d_prev); ikut di deploy")
    p.add_argument("--save-every", type=int, default=0, help="simpan ckpt_<iter>.pt tiap N iterasi (0 = tidak)")
    p.add_argument("--out", default="runs/paper")
    a = p.parse_args()

    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)

    over = dict(w_alpha=a.w_alpha, w_e=a.w_e, w_dact=a.w_dact, progress_mode=a.progress_mode,
                c_term=a.c_term, fail_penalty=a.fail_penalty, e_max=a.e_max,
                alive_bonus=a.alive_bonus, fail_penalty_per_step=a.fail_penalty_per_step,
                terminate_on_fov_loss=False if a.no_fov_terminate else None,
                blind_when_out_of_fov=True if a.blind else None,
                w_psi=a.w_psi, err_norm=a.err_norm, e_ref=a.e_ref, psi_ref_deg=a.psi_ref_deg,
                err_shape=a.err_shape, obs_version=a.obs_version, rho=a.rho,
                err_source=a.err_source, err_mix=a.err_mix, cte_cost_source=a.cte_cost_source,
                he_cost_mode=a.he_cost_mode, he_cost_ref_deg=a.he_cost_ref_deg, he_cost_max_deg=a.he_cost_max_deg,
                act_filter_beta=a.act_filter_beta)
    over = {k: v for k, v in over.items() if v is not None}
    cfg = PRESETS[a.preset](**over)
    use_e = a.e_max is not None
    use_he = a.he_cost_mode is not None
    envs = [make_env(cfg) for _ in range(a.num_envs)]           # preset lama -> FovPathEnv (sama seperti dulu)
    obs = np.stack([e.reset(seed=int(rng.integers(1 << 30)))[0] for e in envs])
    obs_dim, act_dim = obs.shape[1], 1
    agent = Agent(obs_dim, act_dim, symmetric=a.symmetric, cost_e=use_e, cost_he=use_he)
    opt = torch.optim.Adam(agent.parameters(), lr=a.lr, eps=1e-5)
    mult_c = Multiplier(a.lambda_mode, a.cost_limit, a.lambda_init, a.lambda_lr, a.kp, a.ki, a.kd)
    mult_e = Multiplier(a.lambda_mode, a.cost_limit_e, a.lambda_e_init,
                        a.lambda_lr if a.lambda_lr_e is None else a.lambda_lr_e, a.kp, a.ki, a.kd)
    pick = lambda x, d: d if x is None else x
    mult_h = Multiplier(a.lambda_mode, a.cost_limit_he, a.lambda_he_init, pick(a.lambda_lr_he, a.lambda_lr),
                        pick(a.kp_he, a.kp), pick(a.ki_he, a.ki), pick(a.kd_he, a.kd))
    lam, lam_e = mult_c.lam, (mult_e.lam if use_e else 0.0)
    lam_h = mult_h.lam if use_he else 0.0

    T, E = a.rollout, a.num_envs
    B = T * E
    n_iter = a.total_steps // B
    buf = {k: torch.zeros(T, E) for k in ["rew", "cost", "cost_e", "done", "logp", "vr", "vc", "ve"]}
    if use_he:
        buf.update(cost_he=torch.zeros(T, E), vh=torch.zeros(T, E))
    use_caps_t, use_caps_s = a.caps_t > 0, a.caps_s > 0
    if len(a.caps_sigma) == 1:
        caps_sigma = a.caps_sigma[0]                                  # skalar: sama persis dengan perilaku lama
    elif len(a.caps_sigma) == obs_dim:
        caps_sigma = torch.tensor(a.caps_sigma, dtype=torch.float32)
    else:
        raise SystemExit(f"--caps-sigma: 1 atau {obs_dim} nilai, bukan {len(a.caps_sigma)}")
    buf_next = torch.zeros(T, E, obs_dim) if use_caps_t else None     # o_{t+1} (sebelum reset) untuk CAPS temporal
    buf_obs = torch.zeros(T, E, obs_dim)
    buf_u = torch.zeros(T, E, act_dim)
    ep_ret = np.zeros(E); ep_cost = np.zeros(E); ep_cost_e = np.zeros(E); ep_len = np.zeros(E); ep_cost_he = np.zeros(E)
    history, best = [], -np.inf
    t0 = time.time()

    for it in range(1, n_iter + 1):
        done_ret, done_cost, done_cost_e, done_len, done_reach, done_cost_he = [], [], [], [], [], []
        # ------------------------------------------------ 1. rollout
        for t in range(T):
            o = torch.as_tensor(obs, dtype=torch.float32)
            with torch.no_grad():
                d = agent.dist(o)
                u = d.sample()                      # sampel SEBELUM clip
                logp = d.log_prob(u).sum(-1)
                vr, vc, ve = agent.values(o)
                if use_he:
                    buf["vh"][t] = agent.value_he(o)
            buf_obs[t], buf_u[t], buf["logp"][t] = o, u, logp
            buf["vr"][t], buf["vc"][t], buf["ve"][t] = vr, vc, ve
            act = u.clamp(-1, 1).numpy()
            for i, e in enumerate(envs):
                ob, r, term, trunc, info = e.step(act[i])
                if use_caps_t:
                    buf_next[t, i] = torch.as_tensor(ob, dtype=torch.float32)
                c, ce = info["cost"], info["cost_e"]
                ch = info.get("cost_he", 0.0)
                ep_ret[i] += r; ep_cost[i] += c; ep_cost_e[i] += ce; ep_len[i] += 1; ep_cost_he[i] += ch
                if trunc and not term:              # bootstrap pada time-limit
                    with torch.no_grad():
                        o_f = torch.as_tensor(ob, dtype=torch.float32).unsqueeze(0)
                        vr_f, vc_f, ve_f = agent.values(o_f)
                        if use_he:
                            ch += a.gamma_c * agent.value_he(o_f).item()
                    r += a.gamma * vr_f.item(); c += a.gamma_c * vc_f.item(); ce += a.gamma_c * ve_f.item()
                buf["rew"][t, i], buf["cost"][t, i], buf["cost_e"][t, i] = r, c, ce
                if use_he:
                    buf["cost_he"][t, i] = ch
                buf["done"][t, i] = float(term or trunc)
                if term or trunc:
                    done_ret.append(ep_ret[i]); done_cost.append(ep_cost[i]); done_len.append(ep_len[i])
                    done_cost_e.append(ep_cost_e[i]); done_reach.append(info["reached"])
                    done_cost_he.append(ep_cost_he[i] / ep_len[i] if a.he_j == "mean" else ep_cost_he[i])
                    ep_ret[i] = ep_cost[i] = ep_cost_e[i] = ep_len[i] = ep_cost_he[i] = 0
                    ob, _ = e.reset(seed=int(rng.integers(1 << 30)))
                obs[i] = ob

        # ------------------------------------------------ 2. update lambda (Bagian 6.4)
        Jc = float(np.mean(done_cost)) if done_cost else None
        Je = float(np.mean(done_cost_e)) if done_cost_e else None
        lam = mult_c.update(Jc)
        if use_e:
            lam_e = mult_e.update(Je)
        Jh = float(np.mean(done_cost_he)) if done_cost_he else None
        if use_he:
            lam_h = mult_h.update(Jh)

        # ------------------------------------------------ 3. GAE untuk reward & cost
        with torch.no_grad():
            nvr, nvc, nve = agent.values(torch.as_tensor(obs, dtype=torch.float32))
            nvh = agent.value_he(torch.as_tensor(obs, dtype=torch.float32)) if use_he else None
        adv_r, ret_r = gae(buf["rew"], buf["vr"], nvr, buf["done"], a.gamma, a.gae_lambda)
        adv_c, ret_c = gae(buf["cost"], buf["vc"], nvc, buf["done"], a.gamma_c, a.gae_lambda)

        # ------------------------------------------------ 4. advantage gabungan (Bagian 6.2)
        adv_r = (adv_r - adv_r.mean()) / (adv_r.std() + 1e-8)
        adv_c = adv_c - adv_c.mean()
        if use_e:
            adv_e, ret_e = gae(buf["cost_e"], buf["ve"], nve, buf["done"], a.gamma_c, a.gae_lambda)
            adv_e = adv_e - adv_e.mean()
            adv = (adv_r - lam * adv_c - lam_e * adv_e) / (1.0 + lam + lam_e)
        else:
            ret_e = torch.zeros_like(ret_c)
            adv = (adv_r - lam * adv_c) / (1.0 + lam)
        if use_he:      # advantage gabungan umum: (A_R - sum_i lam_i A_i) / (1 + sum_i lam_i)
            adv_h, ret_h = gae(buf["cost_he"], buf["vh"], nvh, buf["done"], a.gamma_c, a.gae_lambda)
            adv_h = adv_h - adv_h.mean()
            num = adv_r - lam * adv_c - lam_h * adv_h
            den = 1.0 + lam + lam_h
            if use_e:
                num, den = num - lam_e * adv_e, den + lam_e
            adv = num / den

        f = lambda x: x.reshape(B, *x.shape[2:])
        b_obs, b_u, b_logp = f(buf_obs), f(buf_u), f(buf["logp"])
        b_adv, b_rr, b_rc, b_re = f(adv), f(ret_r), f(ret_c), f(ret_e)
        b_rh = f(ret_h) if use_he else None
        b_next = f(buf_next) if use_caps_t else None
        caps_log = []

        # ------------------------------------------------ 5. PPO epochs (Bagian 5.4-5.5, 6.3)
        stop = False
        for ep in range(a.epochs):
            perm = torch.randperm(B)
            for s in range(0, B, a.minibatch):
                mb = perm[s:s + a.minibatch]
                d = agent.dist(b_obs[mb])
                logp = d.log_prob(b_u[mb]).sum(-1)
                logratio = logp - b_logp[mb]
                q = logratio.exp()                                  # rasio q_k(theta)
                with torch.no_grad():
                    kl = ((q - 1) - logratio).mean().item()
                if kl > 1.5 * a.target_kl:
                    stop = True
                    break
                A = b_adv[mb]
                pg = -torch.min(q * A, q.clamp(1 - a.clip, 1 + a.clip) * A).mean()
                vr, vc, ve = agent.values(b_obs[mb])
                vloss = ((vr - b_rr[mb]) ** 2).mean() + ((vc - b_rc[mb]) ** 2).mean()
                if use_e:
                    vloss = vloss + ((ve - b_re[mb]) ** 2).mean()
                if use_he:
                    vloss = vloss + ((agent.value_he(b_obs[mb]) - b_rh[mb]) ** 2).mean()
                ent = d.entropy().sum(-1).mean()
                loss = pg + a.vf_coef * vloss - a.ent_coef * ent
                if use_caps_t or use_caps_s:        # CAPS (Mysore dkk., 2021) pada mean policy
                    mu = agent.actor_mean(b_obs[mb])
                    lt = ls = torch.zeros(())
                    if use_caps_t:
                        lt = ((mu - agent.actor_mean(b_next[mb])) ** 2).sum(-1).mean()
                    if use_caps_s:
                        eps = torch.randn_like(b_obs[mb]) * caps_sigma
                        ls = ((mu - agent.actor_mean(b_obs[mb] + eps)) ** 2).sum(-1).mean()
                    loss = loss + a.caps_t * lt + a.caps_s * ls
                    caps_log.append((float(lt), float(ls)))
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                opt.step()
            if stop:
                break

        # ------------------------------------------------ 6. log & checkpoint
        R = float(np.mean(done_ret)) if done_ret else float("nan")
        row = dict(iter=it, steps=it * B, ep_return=R, ep_cost=Jc, lam=lam,
                   ep_len=float(np.mean(done_len)) if done_len else None,
                   reach_rate=float(np.mean(done_reach)) if done_reach else None,
                   std=float(agent.log_std.detach().exp().mean()), kl=kl, time=time.time() - t0)
        if use_e:
            row.update(ep_cost_e=Je, lam_e=lam_e)
        if use_he:
            row.update(ep_cost_he=Jh, lam_he=lam_h)
        if caps_log:
            row.update(caps_t_loss=float(np.mean([x[0] for x in caps_log])), caps_s_loss=float(np.mean([x[1] for x in caps_log])))
        history.append(row)
        ck = dict(model=agent.state_dict(), obs_dim=obs_dim, act_dim=act_dim, preset=a.preset, args=vars(a),
                  symmetric=a.symmetric, cfg_overrides=over, cost_e=use_e, obs_version=cfg.obs_version)
        if use_he:
            ck["cost_he"] = True
        torch.save(ck, f"{a.out}/last.pt")
        if a.save_every and it % a.save_every == 0:
            torch.save(ck, f"{a.out}/ckpt_{it:04d}.pt")
        feasible = Jc is not None and Jc <= a.cost_limit and (not use_e or (Je is not None and Je <= a.cost_limit_e))
        if use_he:
            feasible = feasible and Jh is not None and Jh <= a.cost_limit_he
        if feasible and R > best and it > n_iter // 5:
            best = R
            torch.save(ck, f"{a.out}/best.pt")
        if it % 5 == 0 or it == 1:
            extra = f"| Je {Je if Je is None else round(Je,1)} | lam_e {lam_e:6.3f} " if use_e else ""
            if use_he:
                extra += f"| Jh {Jh if Jh is None else round(Jh, 3)} | lam_h {lam_h:6.3f} "
            print(f"it {it:4d} | steps {it*B:8d} | ret {R:8.2f} | Jc {Jc if Jc is None else round(Jc,2)} "
                  f"| lam {lam:6.3f} {extra}| reach {row['reach_rate']} | std {row['std']:.3f} | {row['time']:.0f}s", flush=True)
    if not os.path.exists(f"{a.out}/best.pt"):
        torch.save(ck, f"{a.out}/best.pt")
    json.dump(history, open(f"{a.out}/history.json", "w"), indent=1)


if __name__ == "__main__":
    main()

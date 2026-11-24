"""Kontroler pembanding dan wrapper policy RL."""
import numpy as np
import torch


class Stanley:
    """Sama dengan MATLAB: delta = psi_err + atan2(ke*crossTrack, v)."""

    def __init__(self, ke=22.6834):
        self.ke = ke

    def __call__(self, env):
        m = env.measured()
        return m["psi"] + np.arctan2(self.ke * m["ct"], max(abs(m["v"]), 1e-3))


class RLPolicy:
    """Policy PPO-Lagrangian deterministik (rata-rata Gaussian)."""

    def __init__(self, path):
        from ppo_lagrangian import Agent
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.agent = Agent(ck["obs_dim"], ck["act_dim"], symmetric=ck.get("symmetric", False),
                           cost_e=ck.get("cost_e", False), cost_he=ck.get("cost_he", False))
        self.agent.load_state_dict(ck["model"])
        self.agent.eval()
        self.args = ck.get("args", {})
        self.obs_dim = ck["obs_dim"]
        self.obs_version = ck.get("obs_version", 1)
        self.preset = ck.get("preset", "paper")
        self.cfg_overrides = ck.get("cfg_overrides", {})   # dipakai env evaluasi (obs_version, err_norm, rho, ...)
        # filter orde-1 perintah setir yang dipakai saat training (bagian dari policy; 0 = tidak ada)
        self.act_filter_beta = float(self.cfg_overrides.get("act_filter_beta", 0.0))

    def act(self, obs):
        if np.shape(obs)[-1] != self.obs_dim:
            raise ValueError(f"Observasi {np.shape(obs)[-1]} dimensi, policy butuh {self.obs_dim} "
                             f"(obs_version {self.obs_version}). Bangun env dengan cfg_overrides checkpoint.")
        with torch.no_grad():
            mu = self.agent.actor_mean(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
        return np.clip(mu.numpy()[0], -1, 1)


def run_episode(env, controller, seed=0):
    """Jalankan satu episode; controller = Stanley (perintah delta) atau RLPolicy (aksi)."""
    obs, info = env.reset(seed=seed)
    log = {k: [info[k]] for k in ["x", "y", "theta", "ct", "psi", "alpha", "h", "delta", "s"]}
    log["cost"] = [0.0]
    log["rho_pt"] = [np.array(info["rho_pt"])]
    done = False
    while not done:
        if isinstance(controller, Stanley):
            obs, r, term, trunc, info = env.step_delta(controller(env))
        else:
            obs, r, term, trunc, info = env.step(controller.act(obs))
        for k in log:
            log[k].append(np.array(info[k]) if k == "rho_pt" else info[k])
        done = term or trunc
    out = {k: np.array(v) for k, v in log.items()}
    out["t"] = np.arange(len(out["x"])) * env.dt
    out["reached"] = info.get("reached", False)
    return out

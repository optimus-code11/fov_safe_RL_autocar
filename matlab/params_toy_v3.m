function P = params_toy_v3()
%PARAMS_TOY_V3  Mobil RC, policy v3 (runs/toy_v3_CDEB_wd10): C+D+E+B, w_dact = 10.
%   Parameter fisik SAMA dengan params_toy.m (rho = 0.35 m); bedanya hanya observasi versi 2
%   (+ kappa_la/kappa_max) dan file policy. Ekspor:
%   python export_policy_mat.py --ckpt runs/toy_v3_CDEB_wd10/best.pt --out matlab/policy_toy_v3.mat
P = params_toy();
P.name        = 'toy_v3';
P.obs_version = 2;                   % HARUS sama dengan policy (main_compare.m memeriksa)
P.noise_kappa_frac = 0;              % noise kappa saat simulasi (dikali kappa_max); nilai training 0.05
P.policy_file = 'policy_toy_v3.mat';
end

function P = params_toy_v3_rho025()
%PARAMS_TOY_V3_RHO025  Mobil RC, policy v3 varian F (runs/toy_v3_CDEBF_wd10): C+D+E+B+F, w_dact = 10.
%   PERHATIAN: rho = 0.25 m adalah parameter FISIK. Pipeline kamera nyata HARUS mengukur alpha, psi_la,
%   dan kappa_la di titik look-ahead 0.25 m (bukan 0.35 m), dan titik itu harus tetap di dalam area lantai
%   yang terlihat kamera. Ekspor:
%   python export_policy_mat.py --ckpt runs/toy_v3_CDEBF_wd10/best.pt --out matlab/policy_toy_v3_rho025.mat
P = params_toy();
P.name        = 'toy_v3_rho025';
P.rho         = 0.25;                % [m] look-ahead (varian F)
P.obs_version = 2;                   % HARUS sama dengan policy (main_compare.m memeriksa)
P.noise_kappa_frac = 0;              % noise kappa saat simulasi (dikali kappa_max); nilai training 0.05
P.ke          = 1.5;                 % gain Stanley untuk rho = 0.25 (tune_stanley.py --preset toy --rho 0.25)
P.policy_file = 'policy_toy_v3_rho025.mat';
fprintf('[params_toy_v3_rho025] rho = %.2f m | R kritis FOV = %.3f m\n', P.rho, P.rho / (2*sin(P.alpha_max)));
end

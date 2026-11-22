function [o, meas, held] = make_obs(m, delta, a_prev, v, P, held)
%MAKE_OBS  Observasi policy (urutan & normalisasi HARUS sama dengan FovPathEnv._obs di Python):
%   obs_version 1: [psi/(pi/4), alpha/alpha_bar, ct/rho, psi_la/(pi/2), delta/delta_max, a_prev, v/v_nom]
%   obs_version 2: + kappa_la/kappa_max, kappa_max = tan(delta_max)/L   (P.obs_version)
%   meas = nilai terukur (dengan noise) untuk Stanley.
%   held = pengukuran valid terakhir [psi alpha ct psi_la kappa] ([] = belum ada). Bila
%   P.blind_when_out_of_fov dan |alpha sebenarnya| >= alpha_bar, pengukuran ditahan di nilai ini
%   (garis tidak terlihat kamera). Sama dengan blind_when_out_of_fov di Python.
if nargin < 6, held = []; end
alpha  = m.alpha  + deg2rad(P.noise_alpha_deg) * randn;
psi    = m.psi    + deg2rad(P.noise_psi_deg)   * randn;
ct     = m.ct     + P.noise_ct_frac * P.rho     * randn;
psi_la = m.psi_la + deg2rad(P.noise_psi_deg)   * randn;
v2 = isfield(P, 'obs_version') && P.obs_version == 2;
kappa_max = tan(P.delta_max) / P.L;                 % kelengkungan maks kendaraan (nominal) [1/m]
kappa = 0;
if v2                                               % noise kappa hanya di v2 (aliran RNG v1 tidak berubah)
    kappa = m.kappa_la + P.noise_kappa_frac * kappa_max * randn;
end
if isfield(P, 'blind_when_out_of_fov') && P.blind_when_out_of_fov
    if abs(m.alpha) >= P.alpha_max && ~isempty(held)
        psi = held(1);  alpha = held(2);  ct = held(3);  psi_la = held(4);  kappa = held(5);
    else
        held = [psi alpha ct psi_la kappa];
    end
end
o = [psi/(pi/4); alpha/P.alpha_max; ct/P.rho; psi_la/(pi/2); delta/P.delta_max; a_prev; v/P.v];
if v2
    o = [o; kappa / kappa_max];                     % obs_version 2: + kappa_la/kappa_max
end
meas.psi = psi;  meas.alpha = alpha;  meas.ct = ct;  meas.v = v;  meas.kappa = kappa;
end

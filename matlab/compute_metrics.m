function M = compute_metrics(lg, P)
%COMPUTE_METRICS  Metrik perbandingan (sama dengan evaluate.py).
a = abs(lg.alpha);
M.rms_ct          = sqrt(mean(lg.ct.^2));
M.max_abs_ct      = max(abs(lg.ct));
M.rms_psi_deg     = rad2deg(sqrt(mean(lg.psi.^2)));
M.max_alpha_deg   = rad2deg(max(a));
M.fov_violations  = sum(a >= P.alpha_max);
M.rms_ddelta_deg  = rad2deg(sqrt(mean(diff(lg.delta).^2)));
M.time_s          = lg.t(end);
M.reached         = lg.reached;
end

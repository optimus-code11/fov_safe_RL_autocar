%TEST_CAR_EQUIVALENCE  Uji kesetaraan Stanley versi mobil: MATLAB (sim_car_stanley) vs Python (car_env).
%   Sebelumnya:  python tools/export_car_mat.py   (membuat car_track.mat & car_ref_python.mat)
P = params_car();
T = load(P.track_file);
R = load('car_ref_python.mat');
lg = sim_car_stanley(P, T);
nP = double(R.steps);  nM = lg.steps;
fprintf('Langkah: Python %d, MATLAB %d | reached Python %d, MATLAB %d\n', nP, nM, R.reached, lg.reached);
n = min(nP, nM) + 1;
f = @(a, b) max(abs(double(a(1:n)) - double(b(1:n))));
d = struct('x', f(R.x(:), lg.x), 'y', f(R.y(:), lg.y), 'theta', f(R.theta(:), lg.theta), ...
           'delta_sent', f(R.delta_sent(:), lg.delta_sent), 'cte_meas', f(R.cte_meas(:), lg.cte_meas), ...
           'he_meas', f(R.he_meas(:), lg.he_meas), 'has_lock', f(R.has_lock(:), lg.has_lock));
disp(d);
lock = lg.has_lock(1:n) > 0;
fprintf('RMS CTE terukur: Python %.4f cm, MATLAB %.4f cm\n', ...
        100*sqrt(mean(double(R.cte_meas(lock)).^2)), 100*sqrt(mean(lg.cte_meas(lock).^2)));
ok = nP == nM && d.x < 1e-6 && d.y < 1e-6 && d.delta_sent < 1e-6 && d.has_lock == 0;
fid = fopen('car_equivalence.txt', 'w');
fprintf(fid, 'MATLAB %s vs Python: langkah %d/%d, max|dx| %.2e, max|dy| %.2e, max|dtheta| %.2e, max|ddelta| %.2e, max|dcte| %.2e, max|dhe| %.2e, lock beda %d -> %s\n', ...
        version('-release'), nM, nP, d.x, d.y, d.theta, d.delta_sent, d.cte_meas, d.he_meas, d.has_lock, ...
        string(ok));
fclose(fid);
if ok, disp('[OK] Stanley versi mobil: MATLAB == Python'); else, disp('[GAGAL] lihat selisih di atas'); end

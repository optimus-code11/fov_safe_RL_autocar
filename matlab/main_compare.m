%% main_compare.m
% Simulasi Stanley vs PPO-Lagrangian (policy hasil training Python) + plot ala skrip paper + video.
% Jalankan dari folder ini. Ganti PRESET ke 'paper' untuk skala mobil penuh.
clear; clc; close all;

PRESET     = 'paper';     % 'toy', 'paper', 'toy_v3' (policy v3, rho 0.35) atau 'toy_v3_rho025' (policy v3, rho 0.25)
MAKE_VIDEO = true;      % simpan animasi MP4 (butuh VideoWriter; MATLAB R2010b+)
FOLLOW_CAM = true;      % video: kamera mengikuti kendaraan
OUT_DIR    = ['results_' PRESET];

P = feval(['params_' PRESET]);   % 'toy', 'paper', 'toy_v3', 'toy_v3_rho025' -> params_<PRESET>.m
if ~exist(OUT_DIR, 'dir'), mkdir(OUT_DIR); end

%% Load policy + cek kecocokan parameter dengan saat training
net = load(P.policy_file);
net_ov = 1;  if isfield(net, 'obs_version'), net_ov = double(net.obs_version); end   % .mat lama = versi 1
P_ov = 1;    if isfield(P, 'obs_version'), P_ov = P.obs_version; end
if net_ov ~= P_ov || size(net.W1, 2) ~= 7 + (P_ov == 2)
    error(['obs_version tidak cocok: policy %s memakai obs_version %d (%d input), params memakai ' ...
           'P.obs_version = %d. Samakan P.obs_version di params_*.m dengan policy.'], ...
          P.policy_file, net_ov, size(net.W1, 2), P_ov);
end
chk ={'L', 'train_L'; 'dt', 'train_dt'; 'v', 'train_v'; 'delta_max', 'train_delta_max'; ...
       'rho', 'train_rho'; 'alpha_max', 'train_alpha_max'; 'delay_steps', 'train_delay_steps'};
for i = 1:size(chk, 1)
    if abs(P.(chk{i,1}) - double(net.(chk{i,2}))) > 1e-6 * max(1, abs(P.(chk{i,1})))
        warning('Parameter %s = %g berbeda dari saat training (%g). Latih ulang policy dengan nilai ini!', ...
                chk{i,1}, P.(chk{i,1}), double(net.(chk{i,2})));
    end
end

%% Simulasi
modes  = {'Stanley', 'PPO-Lagrangian'};
ctrls  = {'stanley', 'rl'};
colors = {[0.12 0.44 0.82], [0.84 0.22 0.17]};
for i = 1:2
    fprintf('Simulasi %s...\n', modes{i});
    R(i) = sim_episode(P, ctrls{i}, net); %#ok<SAGROW>
    Mt(i) = compute_metrics(R(i), P);     %#ok<SAGROW>
end
path = R(1).path;

fprintf('\n%-20s %12s %16s\n', 'Metrik', modes{:});
fn = fieldnames(Mt(1));
for j = 1:numel(fn)
    fprintf('%-20s %12.3f %16.3f\n', fn{j}, double(Mt(1).(fn{j})), double(Mt(2).(fn{j})));
end

%% Figure 1: perbandingan data
f1 = figure('Name', 'Perbandingan', 'Position', [100 100 760 900]);
items = {'ct', 1, 'Cross-track (m)'; 'psi', 180/pi, '\psi_{err} (deg)'; 'alpha', 180/pi, '\alpha (deg)'; ...
         'delta', 180/pi, '\delta (deg)'; 'h', 1, 'h = sin^2\alpha_{max} - sin^2\alpha'};
for s = 1:5
    subplot(5, 1, s); hold on; grid on;
    hL = cell(1, 2);
    for i = 1:2
        hL{i} = plot(R(i).t, R(i).(items{s,1}) * items{s,2}, 'Color', colors{i}, 'LineWidth', 1.5);
    end
    xl = [0 max(R(1).t(end), R(2).t(end))];
    if s == 3, plot(xl, rad2deg(P.alpha_max)*[1 1], 'k--', xl, -rad2deg(P.alpha_max)*[1 1], 'k--'); end
    if s == 4, plot(xl, rad2deg(P.delta_max)*[1 1], 'k:', xl, -rad2deg(P.delta_max)*[1 1], 'k:'); end
    if s == 5, plot(xl, [0 0], 'k-'); end
    ylabel(items{s,3}); xlim(xl);
    if s == 1, legend([hL{:}], modes, 'Location', 'best'); title(sprintf('Stanley vs PPO-Lagrangian (v = %.2f m/s)', P.v)); end
end
xlabel('Waktu (s)');
save_fig(f1, fullfile(OUT_DIR, 'comparison'));

%% Figure 2: trajektori + snapshot FOV di setiap waypoint
f2 = figure('Name', 'Snapshots', 'Position', [100 100 900 560]); hold on; grid on; axis equal;
hP = plot(path.xy(:,1), path.xy(:,2), 'k--', 'LineWidth', 1);
hW = plot(P.waypoints(:,1), P.waypoints(:,2), 'ko', 'MarkerSize', 6, 'LineWidth', 1.2);
dLen = 2 * P.rho;
hT = cell(1, 2);
for i = 1:2
    hT{i} = plot(R(i).x, R(i).y, '-', 'Color', colors{i}, 'LineWidth', 1.3);
end
for i = 1:2
    for w = 1:size(P.waypoints, 1)
        [~, k] = min(hypot(R(i).x - P.waypoints(w,1), R(i).y - P.waypoints(w,2)));
        draw_vehicle(R(i).x(k), R(i).y(k), R(i).theta(k), P.L, colors{i}, 0.4);
        draw_fov(R(i).x(k), R(i).y(k), R(i).theta(k), P.alpha_max, dLen, colors{i}, 0.1);
    end
end
legend([hP hW hT{:}], [{'Path', 'Waypoints'}, modes], 'Location', 'best');
xlabel('X (m)'); ylabel('Y (m)'); title('Trajektori dan FOV di setiap waypoint');
save_fig(f2, fullfile(OUT_DIR, 'snapshots'));

%% Figure 3: phase portrait
f3 = figure('Name', 'Phase'); hold on; grid on;
for i = 1:2
    hT{i} = plot(R(i).ct, rad2deg(R(i).alpha), 'Color', colors{i}, 'LineWidth', 1.4);
end
xl = xlim;
plot(xl, rad2deg(P.alpha_max)*[1 1], 'k--', xl, -rad2deg(P.alpha_max)*[1 1], 'k--');
for i = 1:2
    plot(R(i).ct(1), rad2deg(R(i).alpha(1)), 'o', 'Color', colors{i}, 'MarkerFaceColor', colors{i});
    plot(R(i).ct(end), rad2deg(R(i).alpha(end)), 'x', 'Color', colors{i}, 'MarkerSize', 10, 'LineWidth', 2);
end
legend([hT{:}], modes, 'Location', 'best'); xlabel('Cross-track e_{ct} (m)'); ylabel('\alpha (deg)');
title('Phase portrait: \alpha vs cross-track');
save_fig(f3, fullfile(OUT_DIR, 'phase'));

%% Video
if MAKE_VIDEO
    animate_compare(R, P, modes, colors, fullfile(OUT_DIR, 'animation.mp4'), FOLLOW_CAM);
end
save(fullfile(OUT_DIR, 'results.mat'), 'R', 'Mt', 'P');
fprintf('Selesai. Hasil di folder %s\n', OUT_DIR);

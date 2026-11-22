function lg = sim_car_stanley(P, T)
%SIM_CAR_STANLEY  Stanley versi mobil di lintasan nyata, TANPA noise (port car_env.CarEnv + PiStanley).
%   P = params_car();  T = load(P.track_file);  lg = sim_car_stanley(P, T);
%   Rantai per langkah (sama dengan Python dan stanley_field.py di Pi):
%     Stanley Pi (tahan setir bila lock hilang) -> RateLimiter (state tidak disaturasi) -> saturasi delta_max
%     -> delay d -> gain asimetris g_L/g_R -> kinematika poros depan -> deteksi stiker -> LaneFinish
%   Kecepatan fisik: v = v_ss (1 - exp(-(t - t0)/tau)) (TIDAK memakai v_ref Stanley).
xy = double(T.xy);  s = double(T.s(:));  n = size(xy, 1);
state = double(T.init_pose(:));
t = 0;  rl_y = 0;                                   % RateLimiter Pi, init 0
delta = max(-P.delta_max, min(P.delta_max, rl_y));  % sudut terkirim
queue = repmat(delta, 1, P.delay_steps);
samp = linspace(-0.5, 0.5, 13) * P.dash_length;
last_cte = [];
idx = nearest_idx(xy, state);
[lane, last_cte] = detect(state, idx, T, P, samp, last_cte, s);
lost = double(~lane.has_lock);
N = P.max_steps + 1;
F = {'x','y','theta','delta_sent','delta_phys','cte_meas','he_meas','has_lock','v','t','lost','ct'};
for i = 1:numel(F), lg.(F{i}) = nan(N, 1); end
k = 1;  lg = log_step(lg, k, state, delta, 0, lane, 0, t, lost, ct_of(xy, idx, state));
reached = false;  failed = false;
for step = 1:P.max_steps
    % --- PiStanley
    if lane.has_lock
        vref = P.v_max / (1 + P.slow_cte_gain * abs(lane.cte) + P.slow_he_gain * abs(lane.he));
        vref = max(P.v_min, vref);
        cmd = P.heading_gain * lane.he + atan2(P.k * lane.cte, P.k_soft + abs(vref));
    else
        cmd = rl_y;                                 % tahan setir
    end
    % --- aktuator
    stp = P.steer_rate * max(P.dt, 1e-3);
    rl_y = rl_y + max(-stp, min(stp, cmd - rl_y));
    delta = max(-P.delta_max, min(P.delta_max, rl_y));
    if P.delay_steps > 0
        queue = [queue, delta];  d_app = queue(1);  queue(1) = [];
    else
        d_app = delta;
    end
    if d_app > 0, g = P.g_left; else, g = P.g_right; end
    delta_phys = g * d_app + P.wheel_offset;
    % --- kecepatan fisik & kinematika poros depan
    x = t - P.v_t0;
    if x <= 0, v = 0; else, v = P.v_ss * (1 - exp(-x / P.v_tau)); end
    hd = state(3) + delta_phys;
    state = [state(1) + v * cos(hd) * P.dt;
             state(2) + v * sin(hd) * P.dt;
             mod(state(3) + v * sin(delta_phys) / P.L * P.dt + pi, 2*pi) - pi];
    t = t + P.dt;
    % --- pengukuran
    idx = nearest_idx(xy, state);
    ct = ct_of(xy, idx, state);
    [lane, last_cte] = detect(state, idx, T, P, samp, last_cte, s);
    if lane.has_lock, lost = 0; else, lost = lost + 1; end
    k = k + 1;  lg = log_step(lg, k, state, delta, delta_phys, lane, v, t, lost, ct);
    at_end = s(idx) >= T.dash_s(end) - 0.25;
    lost_lock = lost >= P.lost_frames_stop;
    reached = (idx - 1 >= n - 2) || (lost_lock && at_end);
    failed = abs(ct) >= P.rho || (lost_lock && ~at_end);
    if reached || failed, break; end
end
for i = 1:numel(F), lg.(F{i}) = lg.(F{i})(1:k); end
lg.steps = k - 1;  lg.reached = reached;  lg.failed = failed;
end

% ======================================================================================
function idx = nearest_idx(xy, state)
[~, idx] = min((xy(:,1) - state(1)).^2 + (xy(:,2) - state(2)).^2);
end

function ct = ct_of(xy, idx, state)
dxp = xy(idx,1) - state(1);  dyp = xy(idx,2) - state(2);
ct = dyp * cos(state(3)) - dxp * sin(state(3));
end

function lg = log_step(lg, k, state, delta, delta_phys, lane, v, t, lost, ct)
lg.x(k) = state(1);  lg.y(k) = state(2);  lg.theta(k) = state(3);
lg.delta_sent(k) = delta;  lg.delta_phys(k) = delta_phys;
lg.cte_meas(k) = lane.cte;  lg.he_meas(k) = lane.he;  lg.has_lock(k) = lane.has_lock;
lg.v(k) = v;  lg.t(k) = t;  lg.lost(k) = lost;  lg.ct(k) = ct;
end

function r = round_even(z)
% sama dengan numpy.rint (pembulatan setengah ke genap)
r = round(z);
tie = abs(z - fix(z)) == 0.5;
r(tie) = 2 * round(z(tie) / 2);
end

function vis = visible(X, Y, T)
i = round_even((X - T.vis_x_min) / T.vis_res);
j = round_even((Y + T.vis_y_half) / T.vis_res);
[nx, ny] = size(T.vis);
inside = i >= 0 & i < nx & j >= 0 & j < ny;
vis = false(size(X));
vis(inside) = T.vis(sub2ind([nx, ny], i(inside) + 1, j(inside) + 1)) > 0;
end

function [lane, last_cte] = detect(state, idx, T, P, samp, last_cte, s)
% tiruan pipeline kamera + LaneDetector._finish (tanpa noise)
lane = struct('has_lock', false, 'cte', 0, 'he', 0);
px = state(1);  py = state(2);  th = state(3);
s_now = s(idx);
sel = find(T.dash_s(:) > s_now - 0.25 & T.dash_s(:) < s_now + 1.6);
pts = zeros(0, 2);  dirs = zeros(0, 2);
if ~isempty(sel)
    c = cos(th);  sn = sin(th);
    relx = T.dash_xy(sel, 1) - px;  rely = T.dash_xy(sel, 2) - py;
    cX = c * relx + sn * rely;
    cY = -sn * relx + c * rely;
    ang = T.dash_hd(sel);  ang = ang(:) - th;
    SX = cX + cos(ang) * samp;
    SY = cY + sin(ang) * samp;
    vis = visible(SX, SY, T);
    frac = mean(vis, 2);
    vis_len = frac * P.dash_length;
    ok = (frac > 0) & (vis_len >= P.min_aspect * P.dash_width) & ...
         (vis_len * P.dash_width >= P.min_area_ratio * P.cfg_dash_length * P.dash_width);
    for i = find(ok).'
        v_ = vis(i, :);
        p = [mean(SX(i, v_)), mean(SY(i, v_))];
        d = [cos(ang(i)), sin(ang(i))];
        if d(1) < 0, d = -d; end
        pts(end+1, :) = p;  dirs(end+1, :) = d;   %#ok<AGROW>
    end
end
[~, ord] = sort(pts(:, 1));                      % stabil, sama dengan sorted() Python
pts = pts(ord, :);  dirs = dirs(ord, :);
direction = [];
if ~isempty(pts)
    p1 = pts(1, :);  d1 = dirs(1, :);
    direction = d1;
    if size(pts, 1) >= 2
        dd = pts(2, :) - p1;
        if norm(dd) > 1e-6
            dd = dd / norm(dd);
            if dd(1) > 0 && abs(atan2(dd(1) * d1(2) - dd(2) * d1(1), dd * d1.')) < deg2rad(P.consist_deg)
                direction = dd;
            end
        end
    end
end
if ~isempty(direction)
    p1 = pts(1, :);
    he = atan2(direction(2), direction(1));
    cte = p1(2) * direction(1) - p1(1) * direction(2) - P.lane_offset;
    if ~isempty(last_cte) && abs(cte - last_cte) > P.max_jump
        last_cte = [];
    else
        lane.has_lock = true;  lane.cte = cte;  lane.he = he;
        last_cte = cte;
    end
end
end

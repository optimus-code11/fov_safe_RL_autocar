function lg = sim_episode(P, ctrl, net, v)
%SIM_EPISODE  Simulasi satu putaran.
%   ctrl = 'stanley' atau 'rl'; net = policy (boleh [] untuk Stanley); v = kecepatan [m/s] (default P.v)
%   Pipeline steering: perintah -> delay (P.delay_steps) -> rate limit -> saturasi (sama dgn Python/MATLAB paper).
if nargin < 4 || isempty(v), v = P.v; end
rng(P.noise_seed);

path = build_path(P.waypoints, P.num_samples);
th0 = P.theta0;  if isempty(th0), th0 = path.heading(1); end
state = [path.xy(1,1); path.xy(1,2); th0];
goal  = path.xy(end,:);

delta = 0;  a_prev = 0;
queue = zeros(1, P.delay_steps);
m = measure_errors(state, path, P);

N = P.max_steps + 1;
F = {'x','y','theta','ct','psi','alpha','h','delta','lax','lay'};
for i = 1:numel(F), lg.(F{i}) = nan(N,1); end
k = 1;  lg = log_step(lg, k, state, m, delta);

reached = false;
held = [];                                   % pengukuran valid terakhir (mode buta)
for step = 1:P.max_steps
    [o, meas, held] = make_obs(m, delta, a_prev, v, P, held);
    if strcmpi(ctrl, 'rl')
        delta_feed = policy_act(net, o) * P.delta_max;
    else
        delta_feed = meas.psi + atan2(P.ke * meas.ct, max(abs(meas.v), 1e-3));   % Stanley
    end
    % delay
    if P.delay_steps > 0
        queue = [queue, delta_feed];  d_cmd = queue(1);  queue(1) = [];
    else
        d_cmd = delta_feed;
    end
    % rate limit -> saturasi
    ds = max(-P.delta_rate_max*P.dt, min(P.delta_rate_max*P.dt, d_cmd - delta));
    delta = max(-P.delta_max, min(P.delta_max, delta + ds));
    % kinematika (titik depan/sensor, seperti skrip paper)
    omega = v / P.L * tan(delta);
    state = [state(1) + v*cos(state(3))*P.dt;
             state(2) + v*sin(state(3))*P.dt;
             mod(state(3) + omega*P.dt + pi, 2*pi) - pi];
    m = measure_errors(state, path, P);
    a_prev = max(-1, min(1, delta_feed / P.delta_max));
    k = k + 1;  lg = log_step(lg, k, state, m, delta);
    reached = norm(state(1:2).' - goal) < P.goal_tol || m.idx >= path.n - 1;
    if reached || abs(m.ct) >= P.rho, break; end
end

for i = 1:numel(F), lg.(F{i}) = lg.(F{i})(1:k); end
lg.t = (0:k-1).' * P.dt;
lg.reached = reached;
lg.path = path;
lg.v = v;
lg.ctrl = ctrl;

end

function lg = log_step(lg, k, state, m, delta)
lg.x(k) = state(1);  lg.y(k) = state(2);  lg.theta(k) = state(3);
lg.ct(k) = m.ct;  lg.psi(k) = m.psi;  lg.alpha(k) = m.alpha;  lg.h(k) = m.h;
lg.delta(k) = delta;  lg.lax(k) = m.rho_pt(1);  lg.lay(k) = m.rho_pt(2);
end

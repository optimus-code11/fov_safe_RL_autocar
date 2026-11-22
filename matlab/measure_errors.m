function m = measure_errors(state, path, P)
%MEASURE_ERRORS  Error geometris dari state titik depan/sensor (x, y, theta). Konvensi = skrip paper:
%   ct    : lateral titik path terdekat di frame kendaraan (+ = path di KIRI)
%   psi   : wrap(theta_ref - theta)              (+ = path mengarah ke kiri)
%   alpha : asin(y_r / rho), y_r = lateral look-ahead point
%   psi_la: arah path di look-ahead point relatif heading (terlihat kamera)
p = state(1:2).';  th = state(3);
d2 = (path.xy(:,1) - p(1)).^2 + (path.xy(:,2) - p(2)).^2;
[~, idx] = min(d2);
dxp = path.xy(idx,1) - p(1);  dyp = path.xy(idx,2) - p(2);
m.ct  = dyp*cos(th) - dxp*sin(th);
m.psi = wrap_pi(path.heading(idx) - th);
[rp, ridx] = find_point_at_distance(path, idx, p, P.rho);
dx = rp(1) - p(1);  dy = rp(2) - p(2);
y_r = -sin(th)*dx + cos(th)*dy;
m.alpha  = asin(max(min(y_r / max(P.rho, 1e-9), 0.999999), -0.999999));
m.psi_la = wrap_pi(path.heading(ridx) - th);
m.h      = sin(P.alpha_max)^2 - sin(m.alpha)^2;
% kelengkungan rata-rata path antara titik terdekat dan look-ahead (+ = belok kiri); obs_version 2
ds = path.s(ridx) - path.s(idx);
if ds > 1e-6
    m.kappa_la = wrap_pi(path.heading(ridx) - path.heading(idx)) / ds;
else
    m.kappa_la = 0;
end
m.idx    = idx;
m.rho_pt = rp;
end

function a = wrap_pi(a)
a = mod(a + pi, 2*pi) - pi;
end

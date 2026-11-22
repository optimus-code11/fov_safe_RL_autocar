function animate_compare(R, P, modes, colors, out_file, follow)
%ANIMATE_COMPARE  Video MP4: kendaraan, wedge FOV, garis ke look-ahead point, jejak, grafik alpha & CTE.
%   Wedge berkedip merah saat |alpha| >= alpha_max (look-ahead keluar FOV).
if nargin < 6, follow = false; end
if exist('VideoWriter', 'file') ~= 2 && exist('VideoWriter', 'class') ~= 8
    warning('VideoWriter tidak tersedia -> video dilewati.'); return;
end
nR = numel(R);
nF = max(arrayfun(@(r) numel(r.t), R));
path = R(1).path;  wp = P.waypoints;
amax = P.alpha_max;  dLen = 2 * P.rho;
T_end = (nF - 1) * P.dt;

vw = VideoWriter(out_file, 'MPEG-4');
vw.FrameRate = round(1 / P.dt);
open(vw);

fig = figure('Color', 'w', 'Position', [50 50 1200 800]);
ax  = subplot(3, 1, [1 2]); hold(ax, 'on'); grid(ax, 'on'); axis(ax, 'equal');
plot(ax, path.xy(:,1), path.xy(:,2), 'k--', 'LineWidth', 1);
hWp = scatter(ax, wp(:,1), wp(:,2), 40, 'w', 'filled', 'MarkerEdgeColor', 'k');
pad = 3 * P.rho;
full = [min(path.xy(:,1))-pad, max(path.xy(:,1))+pad, min(path.xy(:,2))-pad, max(path.xy(:,2))+pad];
axis(ax, full);  xlabel(ax, 'X (m)');  ylabel(ax, 'Y (m)');
axa = subplot(3, 1, 3); hold(axa, 'on'); grid(axa, 'on');
plot(axa, [0 T_end], rad2deg(amax)*[1 1], 'k--', [0 T_end], -rad2deg(amax)*[1 1], 'k--');
xlim(axa, [0 T_end]); ylabel(axa, '\alpha (deg)'); xlabel(axa, 'Waktu (s)');
amx = max(arrayfun(@(r) max(abs(r.alpha)), R));
ylim(axa, 1.15 * rad2deg(max(amx, amax)) * [-1 1]);

set(fig, 'CurrentAxes', ax);           % patch kendaraan/FOV harus di peta, bukan di grafik alpha
for i = 1:nR
    H(i).trail = plot(ax, nan, nan, '-', 'Color', colors{i}, 'LineWidth', 1.6); %#ok<AGROW>
    H(i).fov   = draw_fov(0, 0, 0, amax, dLen, colors{i}, 0.15);
    H(i).car   = draw_vehicle(0, 0, 0, P.L, colors{i}, 0.7);
    H(i).los   = plot(ax, nan, nan, '-', 'Color', colors{i}, 'LineWidth', 1.2);
    H(i).la    = plot(ax, nan, nan, 'o', 'Color', 'k', 'MarkerFaceColor', colors{i});
    H(i).al    = plot(axa, nan, nan, '-', 'Color', colors{i}, 'LineWidth', 1.5);
end
hCur = plot(axa, [0 0], ylim(axa), '-', 'Color', [0.4 0.4 0.4]);
legend(axa, [H.al], modes, 'Location', 'northeast');
hTxt = text(ax, 0.01, 0.98, '', 'Units', 'normalized', 'VerticalAlignment', 'top', ...
            'FontName', 'Courier', 'FontSize', 9, 'BackgroundColor', [1 1 1], 'EdgeColor', [0.7 0.7 0.7]);
passed = false(size(wp, 1), 1);

hold_frames = round(1.5 / P.dt);
for f = 1:(nF + hold_frames)
    fr = min(f, nF);
    lines = cell(nR, 1);  xs = zeros(nR, 1);  ys = zeros(nR, 1);
    for i = 1:nR
        r = R(i);  k = min(fr, numel(r.t));
        x = r.x(k);  y = r.y(k);  th = r.theta(k);  al = r.alpha(k);
        lost = abs(al) >= amax;
        set(H(i).trail, 'XData', r.x(1:k), 'YData', r.y(1:k));
        W = 0.45 * P.L;  shape = [0 W/2; 0 -W/2; -P.L -W/2; -P.L W/2];
        Rm = [cos(th) -sin(th); sin(th) cos(th)];  pts = shape * Rm.' + [x y];
        set(H(i).car, 'XData', pts(:,1), 'YData', pts(:,2));
        angs = linspace(th - amax, th + amax, 24);
        set(H(i).fov, 'XData', [x, x + dLen*cos(angs)], 'YData', [y, y + dLen*sin(angs)]);
        if lost && mod(floor(f/3), 2) == 0
            set(H(i).fov, 'FaceColor', [1 0 0], 'FaceAlpha', 0.35);
        else
            set(H(i).fov, 'FaceColor', colors{i}, 'FaceAlpha', 0.15 + 0.2*lost);
        end
        set(H(i).los, 'XData', [x r.lax(k)], 'YData', [y r.lay(k)]);
        if lost, set(H(i).los, 'LineStyle', '--'); else, set(H(i).los, 'LineStyle', '-'); end
        set(H(i).la, 'XData', r.lax(k), 'YData', r.lay(k));
        set(H(i).al, 'XData', r.t(1:k), 'YData', rad2deg(r.alpha(1:k)));
        nv = sum(abs(r.alpha(1:k)) >= amax);
        flag = '';  if lost, flag = '  FOV LOST'; elseif k == numel(r.t), flag = '  selesai'; end
        lines{i} = sprintf('%-15s a=%6.1f  e=%6.3f m  d=%5.1f  langgar=%3d%s', modes{i}, rad2deg(al), ...
                           r.ct(k), rad2deg(r.delta(k)), nv, flag);
        passed = passed | hypot(wp(:,1) - x, wp(:,2) - y) < 1.5 * P.L;
        xs(i) = x;  ys(i) = y;
    end
    cdata = repmat([1 1 1], size(wp, 1), 1);  cdata(passed, :) = repmat([0.2 0.7 0.3], sum(passed), 1);
    set(hWp, 'CData', cdata);
    t = (fr - 1) * P.dt;
    set(hCur, 'XData', [t t]);
    set(hTxt, 'String', strjoin(lines.', char(10)));
    title(ax, sprintf('t = %5.2f s  |  v = %.2f m/s  |  FOV \\pm%.0f deg  |  \\rho = %.2f m', ...
                      t, R(1).v, rad2deg(amax), P.rho));
    if follow
        hh = max([2*P.rho, (max(xs)-min(xs))/2 + P.rho, (max(ys)-min(ys))/2 + P.rho]);
        ratio = (full(2) - full(1)) / (full(4) - full(3));
        axis(ax, [mean(xs) - ratio*hh, mean(xs) + ratio*hh, mean(ys) - hh, mean(ys) + hh]);
    end
    drawnow;
    writeVideo(vw, getframe(fig));
end
close(vw);
close(fig);
fprintf('Video tersimpan: %s\n', out_file);
end

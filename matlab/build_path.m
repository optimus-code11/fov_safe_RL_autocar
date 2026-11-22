function path = build_path(wp, n)
%BUILD_PATH  Path halus dari waypoint (pchip terhadap panjang busur waypoint), sama dengan skrip paper.
if nargin < 2, n = 3000; end
s_wp = [0; cumsum(sqrt(sum(diff(wp).^2, 2)))];
s = linspace(0, s_wp(end), n)';
x = pchip(s_wp, wp(:,1), s);
y = pchip(s_wp, wp(:,2), s);
path.xy = [x(:) y(:)];
hd = atan2(diff(path.xy(:,2)), diff(path.xy(:,1)));
path.heading = [hd; hd(end)];
path.s = [0; cumsum(sqrt(sum(diff(path.xy).^2, 2)))];   % panjang busur sebenarnya
path.n = n;
path.waypoints = wp;
end

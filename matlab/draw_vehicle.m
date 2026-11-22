function h = draw_vehicle(xf, yf, theta, L, col, alpha_face)
%DRAW_VEHICLE  Badan kendaraan dengan titik acuan di depan (seperti skrip paper).
if nargin < 6, alpha_face = 0.4; end
W = 0.45 * L;
shape = [0 W/2; 0 -W/2; -L -W/2; -L W/2];
Rm = [cos(theta) -sin(theta); sin(theta) cos(theta)];
pts = shape * Rm.' + [xf yf];
h = patch(pts(:,1), pts(:,2), col, 'FaceAlpha', alpha_face, 'EdgeColor', 'k');
end

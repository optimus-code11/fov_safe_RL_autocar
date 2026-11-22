function h = draw_fov(x, y, theta, alpha_max, dLen, col, alpha_face)
%DRAW_FOV  Wedge FOV kamera (+-alpha_max) sepanjang dLen.
if nargin < 7, alpha_face = 0.1; end
angs = linspace(theta - alpha_max, theta + alpha_max, 24);
h = patch([x, x + dLen*cos(angs)], [y, y + dLen*sin(angs)], col, ...
          'FaceAlpha', alpha_face, 'EdgeColor', col, 'LineStyle', ':');
end

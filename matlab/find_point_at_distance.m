function [p, idx_out] = find_point_at_distance(path, startIdx, refPos, R)
%FIND_POINT_AT_DISTANCE  Titik pada path yang berjarak R dari refPos (port findPointAtDistanceOnPath).
%   idx_out = indeks sampel path di sisi jauh segmen tempat titik ditemukan.
xy = path.xy;  N = size(xy, 1);  idx = startIdx;
d0 = norm(xy(idx,:) - refPos);
if abs(d0 - R) < 1e-9
    p = xy(idx,:);  idx_out = idx;  return;
end
if d0 < R
    while idx < N && norm(xy(idx,:) - refPos) < R
        idx = idx + 1;
    end
    p1 = xy(idx-1,:);  p2 = xy(idx,:);
    d1 = norm(p1 - refPos);  d2 = norm(p2 - refPos);
    t = (R - d1) / (d2 - d1 + 1e-12);  t = max(0, min(1, t));
    p = p1 + t*(p2 - p1);  idx_out = idx;
else
    while idx > 1 && norm(xy(idx,:) - refPos) > R
        idx = idx - 1;
    end
    if idx <= 1
        p = xy(1,:);  idx_out = 1;  return;
    end
    i1 = idx;  i2 = min(idx+1, N);
    p1 = xy(i1,:);  p2 = xy(i2,:);
    d1 = norm(p1 - refPos);  d2 = norm(p2 - refPos);
    t = (R - d1) / (d2 - d1 + 1e-12);  t = max(0, min(1, t));
    p = p1 + t*(p2 - p1);  idx_out = i2;
end
end

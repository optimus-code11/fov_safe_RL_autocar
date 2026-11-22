function a = policy_act(net, o)
%POLICY_ACT  Aksi deterministik policy PPO-Lagrangian: a = clip(mu(o), -1, 1).
%   net: struct dari load(policy_*.mat) -> W1,b1,W2,b2,W3,b3,symmetric,mirror
%   o  : observasi 7x1 (lihat make_obs.m)
o = o(:);
a = mlp(net, o);
if net.symmetric
    a = 0.5 * (a - mlp(net, o .* net.mirror(:)));   % mu(Mo) = -mu(o) -> mu(0) = 0
end
a = max(min(a, 1), -1);
end

function y = mlp(net, x)
h1 = tanh(net.W1*x + net.b1(:));
h2 = tanh(net.W2*h1 + net.b2(:));
y  = net.W3*h2 + net.b3(:);
end

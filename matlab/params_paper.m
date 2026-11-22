function P = params_paper()
%PARAMS_PAPER  Parameter simulasi paper (skala mobil penuh). Sama dengan paper_config() di config.py.
P.name = 'paper';
P.L = 2.7;  P.dt = 0.05;  P.v = 10.0;
P.delta_max = deg2rad(40);  P.delta_rate_max = deg2rad(360);  P.delay_steps = 0;
P.rho = 4.0;  P.fov_deg = 66;  P.alpha_max = deg2rad(P.fov_deg/2);
P.noise_alpha_deg = 0;  P.noise_psi_deg = 0;  P.noise_ct_frac = 0;  P.noise_seed = 0;
P.blind_when_out_of_fov = false;   % true: pengukuran ditahan di nilai valid terakhir saat |alpha| >= alpha_bar
P.obs_version = 1;  P.noise_kappa_frac = 0;   % versi observasi (HARUS sama dengan policy) & noise kappa
P.path_scale = 1.0;
P.waypoints = [0 0; 15 0; 30 5; 45 -20; 60 -5; 80 0];
P.theta0 = 0;  P.num_samples = 3000;  P.goal_tol = 0.75;  P.max_steps = 5000;
P.ke = 12.0;
P.policy_file = 'policy_paper.mat';
end

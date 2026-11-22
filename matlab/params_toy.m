function P = params_toy()
%PARAMS_TOY  Parameter mobil RC dengan servo steering.
%   [TERUKUR] = sudah diukur, [TEBAKAN] = GANTI dengan hasil pengukuran.
%   Nilai di sini HARUS sama dengan toy_config() di config.py saat training policy.

P.name = 'toy';

% ---------------- kendaraan
P.L              = 0.135;            % [TERUKUR] wheelbase [m]
P.dt             = 1/30;             % [TEBAKAN] periode loop kamera->PWM [s]
P.v              = 0.6;              % [TEBAKAN] kecepatan nyata [m/s]
P.delta_max      = deg2rad(25);      % [TEBAKAN] sudut steering maks [rad] (sisi terkecil kiri/kanan)
P.delta_rate_max = deg2rad(300);     % [TEBAKAN] laju servo [rad/s]
P.delay_steps    = 2;                % [TEBAKAN] latensi total / dt  [langkah]

% ---------------- kamera / persepsi
P.rho            = 0.35;             % [TEBAKAN] jarak look-ahead [m]
P.fov_deg        = 62;               % [TEBAKAN] FOV efektif penuh [deg]; alpha_bar = fov/2
P.alpha_max      = deg2rad(P.fov_deg/2);

% ---------------- noise sensor saat simulasi (0 = ideal). Nilai training: 1.5 deg, 1.5 deg, 0.03
P.noise_alpha_deg = 0;
P.noise_psi_deg   = 0;
P.noise_ct_frac   = 0;               % dikali rho
P.noise_seed      = 0;
P.blind_when_out_of_fov = false;     % true: pengukuran ditahan di nilai valid terakhir saat |alpha| >= alpha_bar
P.obs_version     = 1;               % 1 = 7 observasi lama; 2 = + kappa_la/kappa_max (HARUS sama dengan policy)
P.noise_kappa_frac = 0;              % noise kappa (dikali kappa_max); nilai training 0.05

% ---------------- lintasan: path paper diperkecil 10x (8 m x 2.5 m). Ganti dengan lintasanmu [m].
P.path_scale  = 0.1;
P.waypoints   = [0 0; 15 0; 30 5; 45 -20; 60 -5; 80 0] * P.path_scale;
P.theta0      = 0;                   % heading awal [rad]; [] = ikuti arah path di titik awal
P.num_samples = 3000;
P.goal_tol    = 0.75 * P.path_scale; % berhenti bila sedekat ini ke goal [m]
P.max_steps   = 1500;

% ---------------- kontroler
P.ke          = 3.0;                 % gain Stanley (hasil tune_stanley.py --preset toy, path acak)
P.policy_file = 'policy_toy.mat';    % hasil export_policy_mat.py

% ---------------- pemeriksaan cepat
R_turn = P.L / tan(P.delta_max);
R_fov  = P.rho / (2*sin(P.alpha_max));
fprintf('[params_toy] R belok min = %.3f m | R kritis FOV = %.3f m (tikungan lebih tajam -> pasti memotong)\n', R_turn, R_fov);
end

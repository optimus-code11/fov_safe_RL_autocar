function P = params_car()
%PARAMS_CAR  Mobil asli (run Pi 21 Nov 2026), sama dengan preset "car" di config.py (CarConfig).
%   Sumber angka: README.md bagian "Preset car" dan results/car/validation/fit.json.
%   Lintasan nyata, posisi stiker, dan tabel visibilitas kamera diekspor dari Python:
%     python tools/export_car_mat.py   ->  car_track.mat (+ car_ref_python.mat untuk uji kesetaraan)
P.name   = 'car';
% --- kendaraan & aktuator (rantai Pi: RateLimiter -> saturasi -> delay -> gain asimetris)
P.L          = 0.135;              % [m]   wheelbase (diukur)
P.dt         = 1/30;               % [s]   periode loop
P.delta_max  = deg2rad(25);        % [rad] vehicle.max_steer_deg (config Pi)
P.steer_rate = deg2rad(200);       % [rad/s] controller.steer_rate_deg_s (RateLimiter software)
P.delay_steps = 2;                 % [langkah] tidak teridentifikasi dari run ini (nilai tengah)
P.g_left     = 0.554;              % [fit] delta_nyata = g_left * delta  (delta > 0)
P.g_right    = 1.662;              % [fit] = 3 x g_left (rasio servo_us_per_deg kanan/kiri di config Pi)
P.wheel_offset = 0;                % [rad]
P.rho        = 0.40;               % [m]   look-ahead (controller.blf.rho_m)
% --- kecepatan FISIK (terpisah dari v_ref Stanley): v = v_ss (1 - exp(-(t - t0)/tau)), t > t0
P.v_ss = 0.110;  P.v_t0 = 0.49;  P.v_tau = 2.08;
% --- detektor (LaneDetector Pi)
P.dash_length = 0.058;  P.dash_width = 0.015;  P.min_aspect = 1.5;
P.min_area_ratio = 0.10;  P.cfg_dash_length = 0.06;
P.max_jump = 0.10;  P.lost_frames_stop = 8;  P.lane_offset = 0;  P.consist_deg = 35;
% --- Stanley Pi (controllers.py: stanley_steer + speed_profile)
P.k = 1.0;  P.k_soft = 0.1;  P.heading_gain = 1.0;
P.v_max = 0.3;  P.v_min = 0.12;  P.slow_cte_gain = 4.0;  P.slow_he_gain = 1.0;
P.max_steps = 3000;
P.track_file = 'car_track.mat';
end

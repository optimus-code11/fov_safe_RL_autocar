# Tahap 2: sapuan bobot reward (3 seed per kombinasi)

Dasar = car_v2abs_feas (w_psi 1, w_alpha 0.2, w_e 2, e_ref 0.03 m, psi_ref 10 deg, w_dact 10, err_norm abs, e_max 0.04,
PID-Lagrangian kp 0.1 ki 0.02, symmetric, blind, no-fov-terminate, 2M langkah), preset `car_final`.

**Dasar pemilihan bobot (diagnostik di lintasan nyata, seed noise 0):** HE detektor (metrik KAK) berkorelasi 0.96–0.98 dengan
alpha (sudut titik look-ahead) dan hanya 0.31–0.52 dengan psi geometris yang dipakai reward. Jadi kenop utama HE adalah w_alpha.
Osilasi (car_v2abs_feas best.pt 2.5 deg, last.pt 0.5 deg) ditekan dengan w_dact.

**Batas cost (`costs_car_final.json`):** semua kontroler acuan selesai 100 % di distribusi baru, sehingga aturan lama
("acuan = tingkat selesai tertinggi") jatuh ke best.pt s2 dengan J_E = 0, yaitu d_e = 0 (tidak bermakna). Acuan diganti ke Stanley k = 1.2
(Stanley KAK terkuat, yang CTE-nya harus dikalahkan): J_C 14.1, J_E 21.5, +15 % -> **d = 16.2, d_e = 24.7**.
J_C ~14 untuk SEMUA kontroler (frame tanpa lock struktural), jadi batas lock praktis tidak mengikat.

| Varian | w_dact | w_alpha | w_psi | w_e | e_ref |
|---|---|---|---|---|---|
| c1 | 30 | 1 | 1 | 2 | 0.03 |
| c2 | 30 | 3 | 1 | 2 | 0.03 |
| c3 | 100 | 1 | 1 | 2 | 0.03 |
| c4 | 100 | 3 | 1 | 2 | 0.03 |
| c5 | 30 | 3 | 3 | 2 | 0.03 |
| c6 | 30 | 3 | 1 | 3 | 0.03 |

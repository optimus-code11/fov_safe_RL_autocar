# Distribusi path training/validasi `car_he` vs `car_final` (600 path, R_min NYATA = 1/max|kappa| setelah perataan)

| preset | R_min 0.5–0.8 m | 0.8–1.5 m | ≥ 1.5 m | R_min median [m] | total belok median [deg] |
|---|---|---|---|---|---|
| car_he | 60 % | 38 % | 3 % | 0.76 | 164 |
| car_final | 16 % | 61 % | 23 % | 1.22 | 90 |
| lintasan nyata (uji saja) | R_min 0.50 m | | | | 87 |

Catatan: R_min yang ditarik di generator hanya batas atas |kappa| (busur |kappa| ~ U(0.3, 1/R_min), lalu perataan 0.15 m).
Campuran 0.6/0.4 dengan generator lama hanya memberi ~29 % path benar-benar R < 0.8 m. Karena itu car_he memakai campuran
0.7/0.3 + busur |kappa| ~ U(0.8/R_min, 1/R_min) sehingga proporsi NYATA = 60/38 %. Path car_he lebih banyak berbelok
(total belok median lebih besar) daripada lintasan nyata.

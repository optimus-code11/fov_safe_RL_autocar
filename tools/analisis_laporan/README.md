# Analisis untuk laporan

Skrip yang menghasilkan angka dan gambar hasil di Bab 5 laporan teknis.

| Skrip | Menghasilkan |
|---|---|
| `analisis_mobil.py` | Kolom "Mobil nyata" Tabel 5.2, CTE per bagian lintasan (Tabel 5.4), Gambar 5.3 |
| `gambar_sim_waktu.py` | Gambar 5.2 dan kolom "Simulasi" Tabel 5.4 |
| `common.py` | Gaya gambar dan fungsi metrik bersama |

```
pip install numpy scipy pandas matplotlib
python analisis_mobil.py <folder log>/log.csv --out hasil/mobil_caps_s5_r1
python gambar_sim_waktu.py results/car/final_sim_rl/episode_caps_s5_seed0.csv --out hasil/sim_waktu_caps_s5
```

Hasil yang diharapkan untuk run 7 Desember (`20261207_125652_..._caps_s5`): durasi 26,6 s,
RMS CTE 4,7 cm, CTE maks 15,3 cm, RMS HE 14,1°, lock 93%, osilasi 0,29°, loop p95 35 ms.
